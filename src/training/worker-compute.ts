import { buildNeighborIndex, packNeighborIndex } from '../models/distance-based/neighbor-index';
import { scoreNaiveBayesRow } from '../models/bayesian/sufficient-statistics';
import {
	classWeightedCounts,
	weightedClassifierGain,
	weightedCountTotal
} from '../models/trees/class-weighted-counts';
import { nodeImpurity } from '../models/trees/node-impurity';
import {
	buildClassifierLevelTable,
	buildRegressorLevelTable,
	classCountSums,
	encodeCategoryBitset,
	enumerateCategoricalCandidates,
	leftChildClassCounts,
	leftChildRegressionSums,
	leftCodeSet,
	routeCategorical
} from '../models/trees/categorical-split';
import {
	ArrayStorage,
	NDArrayCore,
	absolute,
	add,
	argmin,
	clip,
	concatenate,
	divide,
	equal,
	exp,
	eye,
	greater,
	log,
	log1p,
	linalg,
	less,
	matmul,
	matvec,
	max,
	maximum,
	mean,
	multiply,
	negative,
	ones,
	reciprocal,
	reshape,
	square,
	sqrt,
	subtract,
	sum,
	take,
	tanh,
	transpose,
	where,
	zeros
} from 'numpy-ts/core';
import { expandPolynomialFeatures } from '../models/linear/polynomial-features';
import { executeLinearRegressionWasmTask } from '../models/linear/linear-regression-wasm';
import { executeLogisticRegressionWasmTask } from '../models/linear/logistic-regression-wasm';
import { initializeKMeansPlusPlus } from '../models/clustering/k-means';
import type { PolynomialRegressionOptions } from '../models/linear/polynomial-regression';
import type { ActivationFunction } from '../models/neural-networks/_base';
import type { MLPStatePayload, WorkerExecutionTask, WorkerTask } from './worker-protocol';
import { rowChunks, TemporaryScope } from './numeric-temporaries';

type RegressionTreeCriterion = 'squared_error' | 'friedman_mse' | 'absolute_error' | 'poisson';

let cancellationCheck: () => boolean = () => false;

/**
 * Execute one pure numerical worker task and return a packed numeric result.
 *
 * @param task - Numerical operation and typed-array operands.
 * @param isCancelled - Cooperative cancellation check called between kernels.
 * @returns Packed numeric task output.
 * @throws {Error} If the task fails numerically or cancellation is requested.
 * @example
 * ```ts
 * const output = executeWorkerTask({ kind: 'warmup' });
 * ```
 */
export function executeWorkerTask(
	task: WorkerTask,
	isCancelled: () => boolean = () => false,
	report?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
): Float64Array {
	return executeProfileTask(task, isCancelled, report, (numericTask) => {
		switch (numericTask.kind) {
			case 'warmup':
				return warmup();
			case 'linear-gradient':
				return executeLinearRegressionWasmTask(numericTask) ?? linearGradient(numericTask);
			case 'linear-ols-statistics':
				return (
					executeLinearRegressionWasmTask(numericTask) ?? linearOlsStatistics(numericTask)
				);
			case 'linear-ols-solve':
				return executeLinearRegressionWasmTask(numericTask) ?? linearOlsSolve(numericTask);
			case 'linear-qr-partial':
				return executeLinearRegressionWasmTask(numericTask) ?? linearQrPartial(numericTask);
			case 'linear-condition-number':
				return linearConditionNumber(numericTask);
			case 'linear-qr-solve':
				return executeLinearRegressionWasmTask(numericTask) ?? linearQrSolve(numericTask);
			case 'logistic-gradient':
				return executeLogisticWasmTask(numericTask);
			case 'logistic-update':
				return executeLogisticWasmTask(numericTask);
			case 'softmax-gradient':
				return softmaxGradient(numericTask);
			case 'mlp-initialize':
				return initializeMlp(numericTask.layerSizes, numericTask.randomState);
			case 'mlp-gradient':
				return mlpGradient(numericTask);
			case 'optimizer-update':
				return optimizerUpdate(numericTask);
			case 'adam-update':
				return adamUpdate(numericTask);
			case 'logistic-lbfgs-step':
				return logisticLbfgsStep(numericTask);
			case 'logistic-coordinate-sweep':
				return logisticCoordinateSweep(numericTask);
			case 'kmeans-assign':
				return kmeansAssign(numericTask);
			case 'kmeans-initialize':
				return kmeansInitialize(numericTask);
			case 'kmeans-reduce':
				return kmeansReduce(
					numericTask.partials,
					numericTask.shardRows,
					numericTask.centers,
					numericTask.clusters,
					numericTask.columns
				);
			case 'pca-moments':
				return pcaMoments(numericTask.features, numericTask.rows, numericTask.columns);
			case 'pca-prepare':
				return pcaPrepare(
					numericTask.partials,
					numericTask.rows,
					numericTask.columns,
					numericTask.scale
				);
			case 'pca-covariance':
				return pcaCovariance(numericTask);
			case 'pca-decompose':
				return pcaDecompose(numericTask);
			case 'pca-transform':
				return pcaTransform(numericTask);
			case 'knn-build-index': {
				const index = buildNeighborIndex(
					numericTask.features,
					numericTask.rows,
					numericTask.columns,
					numericTask.algorithm,
					numericTask.leafSize,
					numericTask.metric,
					numericTask.p,
					isCancelled,
					(update) =>
						report?.({
							completed: update.completed,
							total: update.total,
							force: update.completed === update.total,
							...(numericTask.liveMetrics
								? {
										metrics: {
											indexDepth: update.indexDepth,
											indexNodes: update.indexNodes,
											indexLeaves: update.indexLeaves
										}
									}
								: {})
						})
				);
				return packNeighborIndex(index);
			}
			case 'knn-prepare':
				return prepareKnnShard(numericTask.features, numericTask.targets);
			case 'polynomial-expand':
				return expandPolynomialShard(
					numericTask.features,
					numericTask.rows,
					numericTask.columns,
					numericTask.options
				);
			case 'naive-bayes-stats':
				return naiveBayesStatistics(numericTask);
			case 'tree-split-candidates':
				return treeSplitCandidates(numericTask);
		}
	});
}

/**
 * Execute a LinearRegression task with the TypeScript reference provider.
 *
 * @param task - Linear task whose semantics are shared with the Zig backend.
 * @returns A copied numeric result matching the worker task's declared layout.
 * @throws {Error} If the task is not a supported linear task or its inputs are invalid.
 * @example
 * ```ts
 * const partial = executeLinearTypeScriptTask({
 *   kind: "linear-qr-partial", features: new Float64Array([1]),
 *   targets: new Float64Array([2]), rows: 1, columns: 1, fitIntercept: true,
 * });
 * ```
 * @internal
 */
export function executeLinearTypeScriptTask(
	task: Extract<
		WorkerTask,
		{
			kind:
				| 'linear-gradient'
				| 'linear-ols-statistics'
				| 'linear-ols-solve'
				| 'linear-qr-partial'
				| 'linear-qr-solve'
				| 'optimizer-update'
				| 'adam-update';
		}
	>
): Float64Array {
	switch (task.kind) {
		case 'linear-gradient':
			return linearGradient(task);
		case 'linear-ols-statistics':
			return linearOlsStatistics(task);
		case 'linear-ols-solve':
			return linearOlsSolve(task);
		case 'linear-qr-partial':
			return linearQrPartial(task);
		case 'linear-qr-solve':
			return linearQrSolve(task);
		case 'optimizer-update':
			return optimizerUpdate(task);
		case 'adam-update':
			return adamUpdate(task);
	}
}

/**
 * Execute only linear-regression and polynomial-regression worker tasks.
 *
 * @param task - Worker command dispatched by the orchestrator.
 * @param isCancelled - Cooperative cancellation check for long-running kernels.
 * @returns Packed numeric task output.
 * @throws {Error} If the task belongs to another worker profile or is cancelled.
 * @example
 * ```ts
 * const output = executeLinearWorkerTask({ kind: 'warmup' });
 * ```
 */
export function executeLinearWorkerTask(
	task: WorkerExecutionTask,
	isCancelled: () => boolean = () => false,
	report?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
): Float64Array {
	return executeProfileTask(task, isCancelled, report, (numericTask) => {
		switch (numericTask.kind) {
			case 'warmup':
				return warmup();
			case 'linear-gradient':
				return executeLinearTaskThroughWasm(numericTask);
			case 'linear-ols-statistics':
				return executeLinearTaskThroughWasm(numericTask);
			case 'linear-ols-solve':
				return executeLinearTaskThroughWasm(numericTask);
			case 'linear-qr-partial':
				return executeLinearTaskThroughWasm(numericTask);
			case 'linear-condition-number':
				return linearConditionNumber(numericTask);
			case 'linear-qr-solve':
				return executeLinearTaskThroughWasm(numericTask);
			case 'polynomial-expand':
				return expandPolynomialShard(
					numericTask.features,
					numericTask.rows,
					numericTask.columns,
					numericTask.options
				);
			case 'optimizer-update':
				return executeLinearTaskThroughWasm(numericTask);
			case 'adam-update':
				return adamUpdate(numericTask);
			default:
				throw unsupportedTask('linear', numericTask.kind);
		}
	});
}

/**
 * Execute only logistic-regression worker tasks.
 *
 * @param task - Worker command dispatched by the orchestrator.
 * @param isCancelled - Cooperative cancellation check for long-running kernels.
 * @returns Packed numeric task output.
 * @throws {Error} If the task belongs to another worker profile or is cancelled.
 * @example
 * ```ts
 * const output = executeLogisticWorkerTask({ kind: 'warmup' });
 * ```
 */
export function executeLogisticWorkerTask(
	task: WorkerExecutionTask,
	isCancelled: () => boolean = () => false,
	report?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
): Float64Array {
	return executeProfileTask(task, isCancelled, report, (numericTask) => {
		switch (numericTask.kind) {
			case 'warmup':
				return warmup();
			case 'logistic-gradient':
				return executeLogisticWasmTask(numericTask);
			case 'logistic-update':
				return executeLogisticWasmTask(numericTask);
			case 'softmax-gradient':
				return softmaxGradient(numericTask);
			case 'adam-update':
				return adamUpdate(numericTask);
			case 'logistic-lbfgs-step':
				return logisticLbfgsStep(numericTask);
			case 'logistic-coordinate-sweep':
				return logisticCoordinateSweep(numericTask);
			default:
				throw unsupportedTask('logistic', numericTask.kind);
		}
	});
}

/**
 * Execute only multi-layer perceptron worker tasks.
 *
 * @param task - Worker command dispatched by the orchestrator.
 * @param isCancelled - Cooperative cancellation check for long-running kernels.
 * @returns Packed numeric task output.
 * @throws {Error} If the task belongs to another worker profile or is cancelled.
 * @example
 * ```ts
 * const output = executeMlpWorkerTask({ kind: 'warmup' });
 * ```
 */
export function executeMlpWorkerTask(
	task: WorkerExecutionTask,
	isCancelled: () => boolean = () => false,
	report?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
): Float64Array {
	return executeProfileTask(task, isCancelled, report, (numericTask) => {
		switch (numericTask.kind) {
			case 'warmup':
				return warmup();
			case 'mlp-initialize':
				return initializeMlp(numericTask.layerSizes, numericTask.randomState);
			case 'mlp-gradient':
				return mlpGradient(numericTask);
			case 'optimizer-update':
				return optimizerUpdate(numericTask);
			case 'adam-update':
				return adamUpdate(numericTask);
			default:
				throw unsupportedTask('mlp', numericTask.kind);
		}
	});
}

/**
 * Execute only k-means worker tasks.
 *
 * @param task - Worker command dispatched by the orchestrator.
 * @param isCancelled - Cooperative cancellation check for long-running kernels.
 * @returns Packed numeric task output.
 * @throws {Error} If the task belongs to another worker profile or is cancelled.
 * @example
 * ```ts
 * const output = executeClusteringWorkerTask({ kind: 'warmup' });
 * ```
 */
export function executeClusteringWorkerTask(
	task: WorkerExecutionTask,
	isCancelled: () => boolean = () => false,
	report?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
): Float64Array {
	return executeProfileTask(task, isCancelled, report, (numericTask) => {
		switch (numericTask.kind) {
			case 'warmup':
				return warmup();
			case 'kmeans-assign':
				return kmeansAssign(numericTask);
			case 'kmeans-initialize':
				return kmeansInitialize(numericTask);
			case 'kmeans-reduce':
				return kmeansReduce(
					numericTask.partials,
					numericTask.shardRows,
					numericTask.centers,
					numericTask.clusters,
					numericTask.columns
				);
			default:
				throw unsupportedTask('clustering', numericTask.kind);
		}
	});
}

/**
 * Execute only PCA worker tasks.
 *
 * @param task - Worker command dispatched by the orchestrator.
 * @param isCancelled - Cooperative cancellation check for long-running kernels.
 * @returns Packed numeric task output.
 * @throws {Error} If the task belongs to another worker profile or is cancelled.
 * @example
 * ```ts
 * const output = executePcaWorkerTask({ kind: 'warmup' });
 * ```
 */
export function executePcaWorkerTask(
	task: WorkerExecutionTask,
	isCancelled: () => boolean = () => false,
	report?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
): Float64Array {
	return executeProfileTask(task, isCancelled, report, (numericTask) => {
		switch (numericTask.kind) {
			case 'warmup':
				return warmup();
			case 'pca-moments':
				return pcaMoments(numericTask.features, numericTask.rows, numericTask.columns);
			case 'pca-prepare':
				return pcaPrepare(
					numericTask.partials,
					numericTask.rows,
					numericTask.columns,
					numericTask.scale
				);
			case 'pca-covariance':
				return pcaCovariance(numericTask);
			case 'pca-decompose':
				return pcaDecompose(numericTask);
			case 'pca-transform':
				return pcaTransform(numericTask);
			default:
				throw unsupportedTask('pca', numericTask.kind);
		}
	});
}

/**
 * Execute only decision-tree candidate-scoring worker tasks.
 *
 * @param task - Worker command dispatched by the orchestrator.
 * @param isCancelled - Cooperative cancellation check for long-running kernels.
 * @returns Packed numeric task output.
 * @throws {Error} If the task belongs to another worker profile or is cancelled.
 * @example
 * ```ts
 * const output = executeTreeWorkerTask({ kind: 'warmup' });
 * ```
 */
export function executeTreeWorkerTask(
	task: WorkerExecutionTask,
	isCancelled: () => boolean = () => false,
	report?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
): Float64Array {
	return executeProfileTask(task, isCancelled, report, (numericTask) => {
		switch (numericTask.kind) {
			case 'warmup':
				return warmup();
			case 'tree-split-candidates':
				return treeSplitCandidates(numericTask);
			default:
				throw unsupportedTask('tree', numericTask.kind);
		}
	});
}

/**
 * Execute only k-neighbors preparation tasks.
 *
 * @param task - Worker command dispatched by the orchestrator.
 * @param isCancelled - Cooperative cancellation check for long-running kernels.
 * @returns Packed numeric task output.
 * @throws {Error} If the task belongs to another worker profile or is cancelled.
 * @example
 * ```ts
 * const output = executeNeighborsWorkerTask({ kind: 'warmup' });
 * ```
 */
export function executeNeighborsWorkerTask(
	task: WorkerExecutionTask,
	isCancelled: () => boolean = () => false,
	report?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
): Float64Array {
	return executeProfileTask(task, isCancelled, report, (numericTask) => {
		switch (numericTask.kind) {
			case 'warmup':
				return warmup();
			case 'knn-build-index': {
				const index = buildNeighborIndex(
					numericTask.features,
					numericTask.rows,
					numericTask.columns,
					numericTask.algorithm,
					numericTask.leafSize,
					numericTask.metric,
					numericTask.p,
					isCancelled,
					(update) =>
						report?.({
							completed: update.completed,
							total: update.total,
							force: update.completed === update.total,
							...(numericTask.liveMetrics
								? {
										metrics: {
											indexDepth: update.indexDepth,
											indexNodes: update.indexNodes,
											indexLeaves: update.indexLeaves
										}
									}
								: {})
						})
				);
				return packNeighborIndex(index);
			}
			case 'knn-prepare':
				return prepareKnnShard(numericTask.features, numericTask.targets);
			default:
				throw unsupportedTask('neighbors', numericTask.kind);
		}
	});
}

/**
 * Execute only Naive Bayes sufficient-statistic tasks.
 *
 * @param task - Worker command dispatched by the orchestrator.
 * @param isCancelled - Cooperative cancellation check for long-running kernels.
 * @returns Packed numeric task output.
 * @throws {Error} If the task belongs to another worker profile or is cancelled.
 * @example
 * ```ts
 * const output = executeNaiveBayesWorkerTask({ kind: 'warmup' });
 * ```
 */
export function executeNaiveBayesWorkerTask(
	task: WorkerExecutionTask,
	isCancelled: () => boolean = () => false,
	report?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
): Float64Array {
	return executeProfileTask(task, isCancelled, report, (numericTask) => {
		switch (numericTask.kind) {
			case 'warmup':
				return warmup();
			case 'naive-bayes-stats':
				return naiveBayesStatistics(numericTask);
			default:
				throw unsupportedTask('naive-bayes', numericTask.kind);
		}
	});
}

/**
 * Run a profile dispatch with a worker-local cancellation check installed.
 *
 * @param task - Worker command received by this compute worker.
 * @param isCancelled - Callback that observes message or shared-memory cancellation.
 * @param execute - Profile-specific task dispatch function.
 * @returns Numeric output returned by the selected task handler.
 * @throws {Error} If the task is an SVM command or cancellation was requested.
 * @example
 * ```ts
 * const values = executeProfileTask({ kind: 'warmup' }, () => false, warmup);
 * ```
 */
function executeProfileTask(
	task: WorkerExecutionTask,
	isCancelled: () => boolean,
	report: ((update: import('./worker-protocol').WorkerProgressUpdate) => void) | undefined,
	execute: (
		numericTask: WorkerTask,
		report?: (update: import('./worker-protocol').WorkerProgressUpdate) => void
	) => Float64Array
): Float64Array {
	if (task.kind === 'svc-train' || task.kind === 'svr-train')
		throw unsupportedTask('numeric', task.kind);
	cancellationCheck = isCancelled;
	try {
		checkCancellation();
		return execute(task, report);
	} finally {
		cancellationCheck = () => false;
	}
}

/**
 * Run the small numeric operation used to initialize a worker's WASM path.
 *
 * @returns The one-element warmup result.
 * @throws {Error} If the numeric backend fails to initialize.
 * @example
 * ```ts
 * const output = warmup();
 * ```
 */
function warmup(): Float64Array {
	const scope = new TemporaryScope();
	try {
		return toFloat64(scope.track(add(vector(new Float64Array([1])), 1) as NDArrayCore));
	} finally {
		scope.dispose();
	}
}

/**
 * Create a clear error for a task sent to the wrong worker profile.
 *
 * @param profile - Worker profile that received the command.
 * @param kind - Discriminator of the unsupported command.
 * @returns An error that identifies the profile and task kind.
 * @throws This function does not throw.
 * @example
 * ```ts
 * const error = unsupportedTask('pca', 'kmeans-assign');
 * ```
 */
function unsupportedTask(profile: string, kind: string): Error {
	return new Error(`Worker profile "${profile}" does not support task "${kind}".`);
}

function expandPolynomialShard(
	features: Float64Array,
	rows: number,
	columns: number,
	options: Record<string, unknown>
): Float64Array {
	const expanded = expandPolynomialFeatures(
		matrix(features, rows, columns),
		options as Pick<PolynomialRegressionOptions, 'degree' | 'interactionOnly' | 'includeBias'>
	);
	try {
		return toFloat64(expanded);
	} finally {
		expanded.dispose();
	}
}

function linearOlsStatistics(
	task: Extract<WorkerTask, { kind: 'linear-ols-statistics' }>
): Float64Array {
	const X = matrix(task.features, task.rows, task.columns);
	const y = vector(task.targets);
	const scope = new TemporaryScope();
	try {
		const Xt = scope.track(transpose(X) as NDArrayCore);
		return pack([
			toFloat64(scope.track(matmul(Xt, X) as NDArrayCore)),
			toFloat64(scope.track(matvec(Xt, y) as NDArrayCore)),
			toFloat64(scope.track(sum(X, 0) as NDArrayCore)),
			new Float64Array([
				scalar(scope.track(sum(y) as NDArrayCore)),
				scalar(scope.track(sum(scope.track(square(y) as NDArrayCore)) as NDArrayCore))
			])
		]);
	} finally {
		scope.dispose();
	}
}

/**
 * Compute one row-shard's reduced QR factor and projected target.
 *
 * For the shard design matrix, it returns factors satisfying
 * $$X = QR,\qquad b = Q^T y$$
 * with zero padding when the shard has fewer rows than design columns.
 *
 * @param task - Row-major feature and target shard with an optional intercept column.
 * @returns Padded row-major R, padded Qᵀy, and the squared target norm.
 * @throws {Error} If the shard dimensions are inconsistent or QR fails.
 * @example
 * ```ts
 * const partial = linearQrPartial({
 *   kind: 'linear-qr-partial', features: new Float64Array([1, 2]),
 *   targets: new Float64Array([3]), rows: 1, columns: 2, fitIntercept: true,
 * });
 * ```
 */
function linearQrPartial(task: Extract<WorkerTask, { kind: 'linear-qr-partial' }>): Float64Array {
	if (
		!Number.isSafeInteger(task.rows) ||
		task.rows < 1 ||
		!Number.isSafeInteger(task.columns) ||
		task.columns < 1 ||
		task.features.length !== task.rows * task.columns ||
		task.targets.length !== task.rows
	)
		throw new Error('LinearRegression QR shard dimensions are invalid.');
	if (!task.features.every(Number.isFinite) || !task.targets.every(Number.isFinite))
		throw new Error('LinearRegression QR inputs must be finite.');
	const designColumns = task.columns + (task.fitIntercept ? 1 : 0);
	const X = matrix(task.features, task.rows, task.columns);
	const scope = new TemporaryScope();
	try {
		const design = task.fitIntercept
			? scope.track(
					concatenate(
						[X, scope.track(ones([task.rows, 1]) as NDArrayCore)],
						1
					) as NDArrayCore
				)
			: X;
		const { q, r } = linalg.qr(design, 'reduced') as {
			q: NDArrayCore;
			r: NDArrayCore;
		};
		scope.track(q);
		scope.track(r);
		const y = vector(task.targets);
		const projectedTargets = scope.track(
			matvec(scope.track(transpose(q) as NDArrayCore), y) as NDArrayCore
		);
		const missingRows = designColumns - (r.shape[0] ?? 0);
		const paddedR =
			missingRows > 0
				? scope.track(
						concatenate(
							[r, scope.track(zeros([missingRows, designColumns]) as NDArrayCore)],
							0
						) as NDArrayCore
					)
				: r;
		const paddedTargets =
			missingRows > 0
				? scope.track(
						concatenate([
							scope.track(
								reshape(projectedTargets, [projectedTargets.size]) as NDArrayCore
							),
							scope.track(zeros([missingRows]) as NDArrayCore)
						]) as NDArrayCore
					)
				: projectedTargets;
		return pack([
			toFloat64(
				scope.track(reshape(paddedR, [designColumns * designColumns]) as NDArrayCore)
			),
			toFloat64(paddedTargets),
			new Float64Array([
				scalar(scope.track(sum(scope.track(square(y) as NDArrayCore)) as NDArrayCore))
			])
		]);
	} finally {
		scope.dispose();
	}
}

/** Compute the thin unregularized design spectrum from padded shard factors.
 * @param task - Ordered QR partials and original design dimensions.
 * @returns One condition number, or NaN when the diagnostic is unavailable.
 * @throws {Error} If dimensions do not match the packed factors.
 * @example
 * ```ts
 * linearConditionNumber({ kind: 'linear-condition-number', partials: [partial], fitRows: 1, designColumns: 2 });
 * ```
 * @internal
 */
function linearConditionNumber(
	task: Extract<WorkerTask, { kind: 'linear-condition-number' }>
): Float64Array {
	const p = task.designColumns;
	if (
		!Number.isSafeInteger(p) ||
		p < 1 ||
		!Number.isSafeInteger(task.fitRows) ||
		task.fitRows < 1 ||
		task.partials.length === 0 ||
		!Number.isSafeInteger(task.partials.length * p * p)
	)
		throw new Error('Condition number dimensions are invalid.');
	const stride = p * p + p + 1;
	const factors: NDArrayCore[] = [];
	for (const partial of task.partials) {
		if (partial.length !== stride || !partial.every(Number.isFinite))
			throw new Error('Condition number partial is invalid.');
		factors.push(matrix(partial.subarray(0, p * p), p, p));
	}
	const scope = new TemporaryScope();
	try {
		const values = Array.from(
			toFloat64(
				scope.track(
					linalg.svdvals(
						scope.track(concatenate(factors, 0) as NDArrayCore)
					) as NDArrayCore
				)
			)
		)
			.sort((a, b) => b - a)
			.slice(0, Math.min(task.fitRows, p));
		if (
			values.length !== Math.min(task.fitRows, p) ||
			values.some((value) => !Number.isFinite(value) || value < 0)
		)
			return new Float64Array([NaN]);
		const min = values[values.length - 1]!;
		const ratio = min === 0 ? Infinity : values[0]! / min;
		return new Float64Array([min === 0 || Number.isFinite(ratio) ? ratio : NaN]);
	} catch {
		return new Float64Array([NaN]);
	} finally {
		scope.dispose();
	}
}

/**
 * Reduce QR partials and solve the rank-aware regularized least-squares problem.
 *
 * The solution minimizes
 * $$\min_\beta \|X\beta-y\|_2^2 + \frac{n\alpha}{2}\|D\beta\|_2^2,$$
 * where `D` excludes the intercept and explicitly unregularized features. Column-pivoted QR
 * determines the numerical rank using `rankTolerance` without forming `X^T X`.
 *
 * @param task - Ordered shard partials and solver configuration.
 * @returns Coefficients, intercept, training MSE, and numerical rank.
 * @throws {Error} If partial dimensions or regularization settings are invalid.
 * @example
 * ```ts
 * const solution = linearQrSolve({
 *   kind: 'linear-qr-solve', partials: [partial], rows: 1, columns: 2,
 *   fitIntercept: true, regularization: 0, rankTolerance: 1e-12,
 * });
 * ```
 */
function linearQrSolve(task: Extract<WorkerTask, { kind: 'linear-qr-solve' }>): Float64Array {
	if (
		!Number.isSafeInteger(task.rows) ||
		task.rows < 1 ||
		!Number.isSafeInteger(task.columns) ||
		task.columns < 1 ||
		task.partials.length < 1 ||
		!Number.isFinite(task.regularization) ||
		task.regularization < 0 ||
		!Number.isFinite(task.rankTolerance) ||
		task.rankTolerance < 0
	)
		throw new Error('LinearRegression QR solver options are invalid.');
	const designColumns = task.columns + (task.fitIntercept ? 1 : 0);
	const partialStride = designColumns * designColumns + designColumns + 1;
	const unregularized = task.unregularizedFeatures ?? new Uint32Array();
	for (const feature of unregularized)
		if (feature >= task.columns)
			throw new Error('LinearRegression unregularized feature index is invalid.');
	const rFactors: NDArrayCore[] = [];
	const projectedTargets: NDArrayCore[] = [];
	let targetSquaredNorm = 0;
	for (const partial of task.partials) {
		if (partial.length !== partialStride)
			throw new Error('LinearRegression QR partial has invalid dimensions.');
		if (!partial.every(Number.isFinite))
			throw new Error('LinearRegression QR partials must be finite.');
		rFactors.push(
			matrix(partial.subarray(0, designColumns * designColumns), designColumns, designColumns)
		);
		projectedTargets.push(
			vector(partial.subarray(designColumns * designColumns, partialStride - 1))
		);
		targetSquaredNorm += partial[partialStride - 1]!;
	}
	const scope = new TemporaryScope();
	try {
		const dataR = scope.track(concatenate(rFactors, 0) as NDArrayCore);
		const dataProjectedTargets = scope.track(concatenate(projectedTargets) as NDArrayCore);
		let solveR = dataR;
		let solveTargets = dataProjectedTargets;
		if (task.regularization > 0) {
			const excluded = Array.from(unregularized);
			if (task.fitIntercept) excluded.push(task.columns);
			const penalty = scope.track(
				multiply(
					scope.track(regularizationDiagonal(designColumns, Uint32Array.from(excluded))),
					Math.sqrt((task.rows * task.regularization) / 2)
				) as NDArrayCore
			);
			solveR = scope.track(concatenate([dataR, penalty], 0) as NDArrayCore);
			solveTargets = scope.track(
				concatenate([
					dataProjectedTargets,
					scope.track(zeros([designColumns]) as NDArrayCore)
				]) as NDArrayCore
			);
		}
		const leastSquares = linalg.lstsq(solveR, solveTargets, task.rankTolerance) as {
			x: NDArrayCore;
			s: NDArrayCore;
			residuals: NDArrayCore;
			rank: number;
		};
		scope.track(leastSquares.x);
		scope.track(leastSquares.s);
		scope.track(leastSquares.residuals);
		const parameters = toFloat64(leastSquares.x);
		const residualProjection = scope.track(
			subtract(
				dataProjectedTargets,
				scope.track(matvec(dataR, leastSquares.x) as NDArrayCore)
			) as NDArrayCore
		);
		const projectedNorm = scalar(
			scope.track(
				sum(scope.track(square(dataProjectedTargets) as NDArrayCore)) as NDArrayCore
			)
		);
		const residualNorm = scalar(
			scope.track(sum(scope.track(square(residualProjection) as NDArrayCore)) as NDArrayCore)
		);
		const perpendicularNorm = Math.max(0, targetSquaredNorm - projectedNorm);
		const intercept = task.fitIntercept ? parameters[task.columns]! : 0;
		return pack([
			parameters.slice(0, task.columns),
			new Float64Array([
				intercept,
				Math.max(0, perpendicularNorm + residualNorm) / task.rows,
				leastSquares.rank
			])
		]);
	} finally {
		scope.dispose();
	}
}

/**
 * Execute a LinearRegression kernel through its initialized model WASM module.
 *
 * @param task - Linear numerical task supported by the model artifact.
 * @returns A copied numeric task result.
 * @throws {Error} If the module is not initialized or does not support the task.
 * @example
 * ```ts
 * const partial = executeLinearTaskThroughWasm(task);
 * ```
 */
function executeLinearTaskThroughWasm(task: WorkerTask): Float64Array {
	const result = executeLinearRegressionWasmTask(task);
	if (!result)
		throw new Error('LinearRegression WASM is not initialized or does not support this task.');
	return result;
}

function regularizationDiagonal(columns: number, unregularized: Uint32Array): NDArrayCore {
	const diagonal = eye(columns) as NDArrayCore;
	for (const index of unregularized)
		if (index < columns) diagonal.iset(index * columns + index, 0);
	return diagonal;
}

function linearOlsSolve(task: Extract<WorkerTask, { kind: 'linear-ols-solve' }>): Float64Array {
	const scope = new TemporaryScope();
	try {
		const { columns, rows } = task;
		let cursor = 0;
		const gram = matrix(
			task.statistics.subarray(cursor, (cursor += columns * columns)),
			columns,
			columns
		);
		const xty = vector(task.statistics.subarray(cursor, (cursor += columns)));
		const sumX = vector(task.statistics.subarray(cursor, (cursor += columns)));
		const sumY = task.statistics[cursor]!;
		const ySquared = task.statistics[cursor + 1]!;
		let solveMatrix = gram;
		let rightHandSide = xty;
		let centeredYSquared = ySquared;
		let bias = 0;
		if (task.fitIntercept) {
			const meanY = sumY / rows;
			const outer = scope.track(
				matmul(
					scope.track(reshape(sumX, [columns, 1]) as NDArrayCore),
					scope.track(reshape(sumX, [1, columns]) as NDArrayCore)
				) as NDArrayCore
			);
			solveMatrix = scope.track(
				subtract(gram, scope.track(multiply(outer, 1 / rows) as NDArrayCore)) as NDArrayCore
			);
			rightHandSide = scope.track(
				subtract(xty, scope.track(multiply(sumX, meanY) as NDArrayCore)) as NDArrayCore
			);
			centeredYSquared = ySquared - (sumY * sumY) / rows;
		}
		const regularized = scope.track(
			add(
				solveMatrix,
				scope.track(
					multiply(
						scope.track(
							regularizationDiagonal(
								columns,
								task.unregularizedFeatures ?? new Uint32Array()
							)
						),
						(rows * task.regularization) / 2 + 1e-12
					) as NDArrayCore
				)
			) as NDArrayCore
		);
		const weights = scope.track(
			reshape(
				scope.track(
					linalg.solve(
						regularized,
						scope.track(reshape(rightHandSide, [columns, 1]) as NDArrayCore)
					) as NDArrayCore
				),
				[columns]
			) as NDArrayCore
		);
		if (task.fitIntercept)
			bias =
				sumY / rows -
				scalar(
					scope.track(
						sum(scope.track(multiply(sumX, weights) as NDArrayCore)) as NDArrayCore
					)
				) /
					rows;
		const weightedXty = scalar(
			scope.track(
				sum(scope.track(multiply(weights, rightHandSide) as NDArrayCore)) as NDArrayCore
			)
		);
		const quadratic = scalar(
			scope.track(
				sum(
					scope.track(
						multiply(
							weights,
							scope.track(matvec(solveMatrix, weights) as NDArrayCore)
						) as NDArrayCore
					)
				) as NDArrayCore
			)
		);
		const loss = Math.max(0, (centeredYSquared - 2 * weightedXty + quadratic) / rows);
		return pack([toFloat64(weights), new Float64Array([bias, loss])]);
	} finally {
		scope.dispose();
	}
}

function naiveBayesStatistics(
	task: Extract<WorkerTask, { kind: 'naive-bayes-stats' }>
): Float64Array {
	const classes = task.classCount;
	const columns = task.columns;
	const gaussian = task.algorithm === 'gaussian-nb';
	const width = gaussian
		? classes + 2 * classes * columns + 2 * columns
		: classes + classes * columns;
	const output = new Float64Array(width + (task.scoring ? 3 : 0));
	let scoreSum = 0,
		scoredCount = 0,
		unavailable = false;
	const classCounts = output.subarray(0, classes);
	const featureOffset = classes;
	const squareOffset = featureOffset + classes * columns;
	const globalSumOffset = squareOffset + (gaussian ? classes * columns : 0);
	const globalSquareOffset = globalSumOffset + (gaussian ? columns : 0);
	for (let row = 0; row < task.rows; row += 1) {
		if ((row & 255) === 0) checkCancellation();
		const encoded = task.targets[row]!;
		if (!Number.isInteger(encoded) || encoded < 0 || encoded >= task.classOrder.length)
			throw new Error('Classification targets must be valid zero-based class indices.');
		const classIndex = task.classOrder[encoded]!;
		if (classIndex >= classes)
			throw new Error('A target class is missing from the class mapping.');
		if (task.scoring) {
			const score = scoreNaiveBayesRow(
				task.scoring,
				task.features,
				row,
				columns,
				classIndex,
				task.binarize
			);
			if (score !== undefined) {
				scoredCount++;
				if (!Number.isFinite(score)) unavailable = true;
				else {
					scoreSum += score;
					if (!Number.isFinite(scoreSum)) unavailable = true;
				}
			}
		}
		classCounts[classIndex] = classCounts[classIndex]! + 1;
		for (let column = 0; column < columns; column += 1) {
			const value = task.features[row * columns + column]!;
			const offset = featureOffset + classIndex * columns + column;
			if (task.algorithm === 'multinomial-nb') {
				if (value < 0)
					throw new Error('MultinomialNB requires non-negative feature values (counts).');
				output[offset] = output[offset]! + value;
			} else if (task.algorithm === 'bernoulli-nb') {
				const one = task.binarize === null ? value > 0 : value > task.binarize;
				if (one) output[offset] = output[offset]! + 1;
			} else {
				const delta = value - output[offset]!;
				output[offset] = output[offset]! + delta / classCounts[classIndex]!;
				output[squareOffset + classIndex * columns + column] =
					output[squareOffset + classIndex * columns + column]! +
					delta * (value - output[offset]!);
				const globalDelta = value - output[globalSumOffset + column]!;
				output[globalSumOffset + column] =
					output[globalSumOffset + column]! + globalDelta / (row + 1);
				output[globalSquareOffset + column] =
					output[globalSquareOffset + column]! +
					globalDelta * (value - output[globalSumOffset + column]!);
			}
		}
	}
	if (task.scoring) {
		output[width] = Number.isFinite(scoreSum) ? scoreSum : 0;
		output[width + 1] = scoredCount;
		output[width + 2] = unavailable ? 1 : 0;
	}
	return output;
}

function prepareKnnShard(features: Float64Array, targets: Float64Array): Float64Array {
	const prepared = new Float64Array(features.length + targets.length);
	prepared.set(features);
	prepared.set(targets, features.length);
	return prepared;
}

function treeSplitCandidates(
	task: Extract<WorkerTask, { kind: 'tree-split-candidates' }>
): Float64Array {
	const classifier = task.mode === 'classification';
	const classCounts = new Float64Array(task.classCount);
	let targetSum = 0;
	let targetSquareSum = 0;
	let targetYLogYSum = 0;
	for (const target of task.targets) {
		if (classifier) {
			if (!Number.isInteger(target) || target < 0 || target >= task.classCount)
				throw new Error('Tree targets must be valid encoded class indices.');
			classCounts[target] = classCounts[target]! + 1;
		} else {
			if (task.criterion === 'poisson' && target < 0)
				throw new Error('Poisson tree targets must be non-negative.');
			targetSum += target;
			targetSquareSum += target * target;
			if (target > 0) targetYLogYSum += target * Math.log(target);
		}
	}
	const absoluteTargets =
		!classifier && task.criterion === 'absolute_error'
			? [...new Set(task.targets)].sort((left, right) => left - right)
			: [];
	const absoluteTargetRanks = new Map(absoluteTargets.map((target, index) => [target, index]));
	let absoluteParentImpurity = 0;
	if (absoluteTargets.length > 0) {
		const parentCounts = new Float64Array(absoluteTargets.length + 1);
		const parentSums = new Float64Array(absoluteTargets.length + 1);
		for (const target of task.targets) {
			const rank = absoluteTargetRanks.get(target)!;
			fenwickAdd(parentCounts, rank, 1);
			fenwickAdd(parentSums, rank, target);
		}
		absoluteParentImpurity = absoluteErrorImpurity(parentCounts, parentSums, absoluteTargets);
	}
	const parentImpurity = classifier
		? task.classWeights
			? (() => {
					const counts = classWeightedCounts(classCounts, task.classWeights);
					return nodeImpurity(
						counts,
						weightedCountTotal(counts),
						task.criterion as 'gini' | 'entropy' | 'log_loss'
					);
				})()
			: classImpurity(classCounts, task.rows, task.criterion)
		: task.criterion === 'absolute_error'
			? absoluteParentImpurity
			: regressionImpurityFromStats(
					task.rows,
					targetSum,
					targetSquareSum,
					targetYLogYSum,
					task.criterion as RegressionTreeCriterion
				);
	let parentClassSquares = 0;
	let parentClassEntropyTerms = 0;
	for (const count of classCounts) {
		parentClassSquares += count * count;
		parentClassEntropyTerms += countLog2(count);
	}
	let bestGain = -1;
	let bestFeature = -1;
	let bestThreshold = 0;
	let bestCategories: Uint32Array | undefined;
	for (let feature = task.featureStart; feature < task.featureEnd; feature += 1) {
		checkCancellation();
		if (task.categoricalMask?.[feature]) {
			if (classifier && task.classCount === 1) continue;
			const values = Float64Array.from(
				{ length: task.rows },
				(_, row) => task.features[row * task.columns + feature]!
			);
			const table = classifier
				? buildClassifierLevelTable(
						values,
						task.targets,
						task.classWeights ?? new Float64Array(task.classCount).fill(1),
						task.classCount
					)
				: buildRegressorLevelTable(values, task.targets);
			const mode =
				!classifier || task.classCount === 2
					? 'ordered'
					: table.codes.length <= 8
						? 'exhaustive'
						: 'one-vs-rest';
			for (const mask of enumerateCategoricalCandidates(table, mode, task.classCount)) {
				checkCancellation();
				let leftCount = 0,
					childImpurity = 0;
				let gain: number;
				if (classifier) {
					const left = leftChildClassCounts(table, mask, task.classCount);
					const right = Float64Array.from(left, (v, i) => classCounts[i]! - v);
					const ls = classCountSums(left),
						rs = classCountSums(right);
					leftCount = ls.total;
					if (leftCount < task.minSamplesLeaf || rs.total < task.minSamplesLeaf) continue;
					childImpurity =
						(leftCount / task.rows) *
							classImpurityFromStats(
								leftCount,
								ls.sumSquares,
								ls.entropyTerms,
								task.criterion
							) +
						(rs.total / task.rows) *
							classImpurityFromStats(
								rs.total,
								rs.sumSquares,
								rs.entropyTerms,
								task.criterion
							);
					gain = task.classWeights
						? weightedClassifierGain(
								classCounts,
								left,
								task.classWeights,
								task.criterion as 'gini' | 'entropy' | 'log_loss'
							)
						: parentImpurity - childImpurity;
				} else {
					const left = leftChildRegressionSums(table, mask);
					leftCount = left.count;
					const rightCount = task.rows - leftCount;
					if (leftCount < task.minSamplesLeaf || rightCount < task.minSamplesLeaf)
						continue;
					if (task.criterion === 'absolute_error') {
						const lc = new Float64Array(absoluteTargets.length + 1),
							ls = new Float64Array(absoluteTargets.length + 1),
							rc = new Float64Array(absoluteTargets.length + 1),
							rs = new Float64Array(absoluteTargets.length + 1);
						const codes = leftCodeSet(table, mask);
						for (let row = 0; row < task.rows; row++) {
							const target = task.targets[row]!,
								rank = absoluteTargetRanks.get(target)!;
							const onLeft = routeCategorical(values[row]!, codes);
							fenwickAdd(onLeft ? lc : rc, rank, 1);
							fenwickAdd(onLeft ? ls : rs, rank, target);
						}
						childImpurity =
							(leftCount / task.rows) *
								absoluteErrorImpurity(lc, ls, absoluteTargets) +
							(rightCount / task.rows) *
								absoluteErrorImpurity(rc, rs, absoluteTargets);
					} else {
						childImpurity =
							(leftCount / task.rows) *
								regressionImpurityFromStats(
									leftCount,
									left.sum,
									left.squareSum,
									left.yLogYSum,
									task.criterion as RegressionTreeCriterion
								) +
							(rightCount / task.rows) *
								regressionImpurityFromStats(
									rightCount,
									targetSum - left.sum,
									targetSquareSum - left.squareSum,
									targetYLogYSum - left.yLogYSum,
									task.criterion as RegressionTreeCriterion
								);
					}
					gain = parentImpurity - childImpurity;
				}
				if (gain > bestGain) {
					bestGain = gain;
					bestFeature = feature;
					bestThreshold = Number.NaN;
					bestCategories = leftCodeSet(table, mask);
				}
			}
			continue;
		}
		const ordered = Array.from({ length: task.rows }, (_, row) => ({
			value: task.features[row * task.columns + feature]!,
			target: task.targets[row]!,
			row
		}));
		ordered.sort((left, right) => left.value - right.value || left.row - right.row);
		if (ordered.length < 2) continue;
		let leftCount = 0;
		let leftSum = 0;
		let leftSquareSum = 0;
		let leftYLogYSum = 0;
		const leftAbsoluteCounts = new Float64Array(absoluteTargets.length + 1);
		const leftAbsoluteSums = new Float64Array(absoluteTargets.length + 1);
		const rightAbsoluteCounts = new Float64Array(absoluteTargets.length + 1);
		const rightAbsoluteSums = new Float64Array(absoluteTargets.length + 1);
		if (absoluteTargets.length > 0)
			for (const target of task.targets) {
				const rank = absoluteTargetRanks.get(target)!;
				fenwickAdd(rightAbsoluteCounts, rank, 1);
				fenwickAdd(rightAbsoluteSums, rank, target);
			}
		const leftClasses = new Float64Array(task.classCount);
		let leftClassSquares = 0;
		let rightClassSquares = parentClassSquares;
		let leftClassEntropyTerms = 0;
		let rightClassEntropyTerms = parentClassEntropyTerms;
		for (let index = 0; index < ordered.length - 1; index += 1) {
			if ((index & 255) === 0) checkCancellation();
			const item = ordered[index]!;
			leftCount += 1;
			if (classifier) {
				const oldLeft = leftClasses[item.target]!;
				const oldRight = classCounts[item.target]! - oldLeft;
				leftClasses[item.target] = oldLeft + 1;
				leftClassSquares += 2 * oldLeft + 1;
				rightClassSquares += -2 * oldRight + 1;
				leftClassEntropyTerms += countLog2(oldLeft + 1) - countLog2(oldLeft);
				rightClassEntropyTerms += countLog2(oldRight - 1) - countLog2(oldRight);
			} else {
				leftSum += item.target;
				leftSquareSum += item.target * item.target;
				if (item.target > 0) leftYLogYSum += item.target * Math.log(item.target);
				if (absoluteTargets.length > 0) {
					const rank = absoluteTargetRanks.get(item.target)!;
					fenwickAdd(leftAbsoluteCounts, rank, 1);
					fenwickAdd(leftAbsoluteSums, rank, item.target);
					fenwickAdd(rightAbsoluteCounts, rank, -1);
					fenwickAdd(rightAbsoluteSums, rank, -item.target);
				}
			}
			const rightCount = task.rows - leftCount;
			const next = ordered[index + 1]!;
			if (
				item.value === next.value ||
				leftCount < task.minSamplesLeaf ||
				rightCount < task.minSamplesLeaf
			)
				continue;
			const threshold = item.value / 2 + next.value / 2;
			let childImpurity: number;
			if (classifier) {
				childImpurity =
					(leftCount / task.rows) *
						classImpurityFromStats(
							leftCount,
							leftClassSquares,
							leftClassEntropyTerms,
							task.criterion
						) +
					(rightCount / task.rows) *
						classImpurityFromStats(
							rightCount,
							rightClassSquares,
							rightClassEntropyTerms,
							task.criterion
						);
			} else {
				if (task.criterion === 'absolute_error') {
					childImpurity =
						(leftCount / task.rows) *
							absoluteErrorImpurity(
								leftAbsoluteCounts,
								leftAbsoluteSums,
								absoluteTargets
							) +
						(rightCount / task.rows) *
							absoluteErrorImpurity(
								rightAbsoluteCounts,
								rightAbsoluteSums,
								absoluteTargets
							);
				} else {
					const rightSum = targetSum - leftSum;
					const rightSquareSum = targetSquareSum - leftSquareSum;
					const rightYLogYSum = targetYLogYSum - leftYLogYSum;
					childImpurity =
						(leftCount / task.rows) *
							regressionImpurityFromStats(
								leftCount,
								leftSum,
								leftSquareSum,
								leftYLogYSum,
								task.criterion as RegressionTreeCriterion
							) +
						(rightCount / task.rows) *
							regressionImpurityFromStats(
								rightCount,
								rightSum,
								rightSquareSum,
								rightYLogYSum,
								task.criterion as RegressionTreeCriterion
							);
				}
			}
			const gain =
				classifier && task.classWeights
					? weightedClassifierGain(
							classCounts,
							leftClasses,
							task.classWeights,
							task.criterion as 'gini' | 'entropy' | 'log_loss'
						)
					: parentImpurity - childImpurity;
			if (gain > bestGain) {
				bestGain = gain;
				bestFeature = feature;
				bestThreshold = threshold;
				bestCategories = undefined;
			}
		}
	}
	const result = pack([
		classCounts,
		new Float64Array([
			targetSum,
			targetSquareSum,
			bestGain,
			bestFeature,
			bestThreshold,
			parentImpurity
		])
	]);
	if (!task.categoricalMask) return result;
	const extended = new Float64Array(task.classCount + 14);
	extended.set(result);
	if (bestCategories) encodeCategoryBitset(bestCategories, extended, task.classCount + 6);
	return extended;
}

export function classImpurity(
	counts: Float64Array,
	total: number,
	criterion:
		| 'gini'
		| 'entropy'
		| 'log_loss'
		| 'squared_error'
		| 'friedman_mse'
		| 'absolute_error'
		| 'poisson'
): number {
	if (total === 0) return 0;
	if (criterion === 'gini') {
		let sumSquares = 0;
		for (const count of counts) sumSquares += (count / total) ** 2;
		return 1 - sumSquares;
	}
	let entropy = 0;
	for (const count of counts) {
		if (count === 0) continue;
		const probability = count / total;
		entropy -= probability * Math.log2(probability);
	}
	return entropy;
}

function countLog2(count: number): number {
	return count === 0 ? 0 : count * Math.log2(count);
}

export function classImpurityFromStats(
	total: number,
	sumSquares: number,
	entropyTerms: number,
	criterion:
		| 'gini'
		| 'entropy'
		| 'log_loss'
		| 'squared_error'
		| 'friedman_mse'
		| 'absolute_error'
		| 'poisson'
): number {
	if (total === 0) return 0;
	if (criterion === 'gini') return 1 - sumSquares / (total * total);
	return Math.log2(total) - entropyTerms / total;
}

function fenwickAdd(tree: Float64Array, zeroBasedIndex: number, delta: number): void {
	for (let index = zeroBasedIndex + 1; index < tree.length; index += index & -index)
		tree[index] = tree[index]! + delta;
}

function fenwickPrefix(tree: Float64Array, exclusiveEnd: number): number {
	let total = 0;
	for (let index = exclusiveEnd; index > 0; index -= index & -index) total += tree[index]!;
	return total;
}

function fenwickSelect(tree: Float64Array, rank: number): number {
	let index = 0;
	let bit = 1;
	while (bit << 1 < tree.length) bit <<= 1;
	for (; bit > 0; bit >>= 1) {
		const next = index + bit;
		if (next < tree.length && tree[next]! < rank) {
			index = next;
			rank -= tree[next]!;
		}
	}
	return index;
}

export function absoluteErrorImpurity(
	counts: Float64Array,
	sums: Float64Array,
	targetValues: readonly number[]
): number {
	const count = fenwickPrefix(counts, targetValues.length);
	if (count === 0) return 0;
	const medianIndex = fenwickSelect(counts, Math.ceil(count / 2));
	const median = targetValues[medianIndex]!;
	const lowerCount = fenwickPrefix(counts, medianIndex + 1);
	const lowerSum = fenwickPrefix(sums, medianIndex + 1);
	const totalSum = fenwickPrefix(sums, targetValues.length);
	const upperCount = count - lowerCount;
	return (median * lowerCount - lowerSum + (totalSum - lowerSum) - median * upperCount) / count;
}

function regressionImpurity(values: ArrayLike<number>, criterion: RegressionTreeCriterion): number {
	if (values.length === 0) return 0;
	if (criterion === 'absolute_error') {
		const sorted = Array.from(values).sort((left, right) => left - right);
		const middle = Math.floor(sorted.length / 2);
		const median =
			sorted.length % 2 === 0 ? (sorted[middle - 1]! + sorted[middle]!) / 2 : sorted[middle]!;
		let absolute = 0;
		for (const value of sorted) absolute += Math.abs(value - median);
		return absolute / sorted.length;
	}
	let sum = 0;
	let squaredSum = 0;
	let yLogYSum = 0;
	for (const value of Array.from(values)) {
		if (criterion === 'poisson' && value < 0)
			throw new Error('Poisson tree targets must be non-negative.');
		sum += value;
		squaredSum += value * value;
		if (value > 0) yLogYSum += value * Math.log(value);
	}
	return regressionImpurityFromStats(values.length, sum, squaredSum, yLogYSum, criterion);
}

export function regressionImpurityFromStats(
	count: number,
	sum: number,
	squaredSum: number,
	yLogYSum: number,
	criterion: RegressionTreeCriterion
): number {
	if (count === 0) return 0;
	if (criterion === 'poisson') {
		if (sum === 0) return 0;
		return (2 * (yLogYSum - sum * Math.log(sum / count))) / count;
	}
	return Math.max(0, squaredSum / count - (sum / count) ** 2);
}

function linearGradient(task: Extract<WorkerTask, { kind: 'linear-gradient' }>): Float64Array {
	const scope = new TemporaryScope();
	try {
		const X = matrix(task.features, task.rows, task.columns);
		const y = vector(task.targets);
		const weights = vector(task.weights);
		const error = scope.track(
			subtract(
				scope.track(
					add(scope.track(matvec(X, weights) as NDArrayCore), task.bias) as NDArrayCore
				),
				y
			) as NDArrayCore
		);
		const gradient = scope.track(
			multiply(
				scope.track(matvec(scope.track(transpose(X) as NDArrayCore), error) as NDArrayCore),
				2 / task.totalRows
			) as NDArrayCore
		);
		return pack([
			toFloat64(gradient),
			new Float64Array([
				(2 * scalar(scope.track(sum(error) as NDArrayCore))) / task.totalRows,
				scalar(scope.track(sum(scope.track(square(error) as NDArrayCore)) as NDArrayCore))
			])
		]);
	} finally {
		scope.dispose();
	}
}

function executeLogisticWasmTask(
	task: Extract<WorkerTask, { kind: 'logistic-gradient' | 'logistic-update' }>
): Float64Array {
	const output = executeLogisticRegressionWasmTask(task);
	if (!output)
		throw new Error('LogisticRegression WASM is not initialized in this compute worker.');
	return output;
}

function initializeMlp(layerSizes: readonly number[], randomState?: number): Float64Array {
	const random = seededRandom(randomState);
	const values = new Float64Array(parameterCount(layerSizes));
	let offset = 0;
	for (let layer = 0; layer < layerSizes.length - 1; layer += 1) {
		checkCancellation();
		const input = layerSizes[layer]!;
		const output = layerSizes[layer + 1]!;
		const limit = Math.sqrt(6 / (input + output));
		for (let index = 0; index < input * output; index += 1)
			values[offset + index] = (random() * 2 - 1) * limit;
		offset += input * output + output;
	}
	return values;
}

function mlpGradient(task: Extract<WorkerTask, { kind: 'mlp-gradient' }>): Float64Array {
	const layers = unpackMlpState(task.state);
	const totals = layers.flatMap((layer) => [
		new Float64Array(layer.weights.size),
		new Float64Array(layer.biases.size)
	]);
	let totalLoss = 0;
	const statistics = new Float64Array(task.mode === 'classification' ? 1 : task.targetCount);
	const callScope = new TemporaryScope();
	try {
		const identity =
			task.mode === 'classification' && !task.binaryClassification
				? callScope.track(eye(task.targetCount, task.targetCount, 0, 'float64'))
				: undefined;
		for (const { start, end } of rowChunks(task.rows, Math.max(...task.state.layerSizes))) {
			checkCancellation();
			const scope = new TemporaryScope();
			try {
				const rows = end - start;
				const targets = task.targets.subarray(
					start * (task.mode === 'regression' ? task.targetCount : 1),
					end * (task.mode === 'regression' ? task.targetCount : 1)
				);
				const X = matrix(
					task.features.subarray(start * task.columns, end * task.columns),
					rows,
					task.columns
				);
				const activations: NDArrayCore[] = [X];
				const preActivations: NDArrayCore[] = [];
				for (let index = 0; index < layers.length; index += 1) {
					checkCancellation();
					const layer = layers[index]!;
					const linear = scope.track(
						matmul(activations[index]!, layer.weights) as NDArrayCore
					);
					for (let row = 0; row < rows; row++)
						for (let column = 0; column < layer.biases.size; column++) {
							const i = row * layer.biases.size + column;
							linear.iset(
								i,
								Number(linear.iget(i)) + Number(layer.biases.iget(column))
							);
						}
					preActivations.push(linear);
					const isOutput = index === layers.length - 1;
					const activationOutput = !isOutput
						? activate(linear, task.activation)
						: task.mode !== 'classification'
							? linear
							: task.binaryClassification
								? activate(linear, 'logistic')
								: softmax(linear);
					activations.push(scope.track(activationOutput));
				}

				const output = activations[activations.length - 1]!;
				let target: NDArrayCore;
				let delta: NDArrayCore;
				let lossSum: number;
				if (task.mode === 'classification') {
					if (task.binaryClassification) {
						target = matrix(targets, rows, 1);
					} else {
						const indices = vector(targets);
						target = scope.track(take(identity!, indices, 0) as NDArrayCore);
					}
					delta = scope.track(
						divide(
							scope.track(subtract(output, target) as NDArrayCore),
							task.totalRows
						) as NDArrayCore
					);
					if (task.binaryClassification) {
						const negativeTarget = scope.track(
							add(scope.track(negative(target) as NDArrayCore), 1) as NDArrayCore
						);
						const positiveLoss = scope.track(
							multiply(
								target,
								scope.track(
									log(
										scope.track(clip(output, 1e-15, 1 - 1e-15) as NDArrayCore)
									) as NDArrayCore
								)
							) as NDArrayCore
						);
						const negativeLoss = scope.track(
							multiply(
								negativeTarget,
								scope.track(
									log(
										scope.track(
											clip(
												scope.track(
													add(
														scope.track(
															negative(output) as NDArrayCore
														),
														1
													) as NDArrayCore
												),
												1e-15,
												1 - 1e-15
											) as NDArrayCore
										)
									) as NDArrayCore
								)
							) as NDArrayCore
						);
						lossSum = -scalar(
							scope.track(
								sum(
									scope.track(add(positiveLoss, negativeLoss) as NDArrayCore)
								) as NDArrayCore
							)
						);
					} else {
						lossSum = -scalar(
							scope.track(
								sum(
									scope.track(
										multiply(
											target,
											scope.track(
												log(
													scope.track(
														clip(
															output,
															1e-15,
															1 - 1e-15
														) as NDArrayCore
													)
												) as NDArrayCore
											)
										) as NDArrayCore
									)
								) as NDArrayCore
							)
						);
					}
				} else {
					target = matrix(targets, rows, task.targetCount);
					const error = scope.track(subtract(output, target) as NDArrayCore);
					delta = scope.track(
						multiply(error, 2 / (task.totalRows * task.targetCount)) as NDArrayCore
					);
					lossSum = scalar(
						scope.track(sum(scope.track(square(error) as NDArrayCore)) as NDArrayCore)
					);
				}

				const deltas: NDArrayCore[] = [delta];
				for (let layer = layers.length - 2; layer >= 0; layer -= 1) {
					checkCancellation();
					delta = scope.track(
						multiply(
							scope.track(
								matmul(
									delta,
									scope.track(
										transpose(layers[layer + 1]!.weights) as NDArrayCore
									)
								) as NDArrayCore
							),
							scope.track(
								activationDerivative(
									preActivations[layer]!,
									activations[layer + 1]!,
									task.activation
								)
							)
						) as NDArrayCore
					);
					deltas.unshift(delta);
				}

				for (let layer = 0; layer < layers.length; layer += 1) {
					checkCancellation();
					const weight = toFloat64(
						scope.track(
							matmul(
								scope.track(transpose(activations[layer]!) as NDArrayCore),
								deltas[layer]!
							) as NDArrayCore
						)
					);
					const bias = toFloat64(scope.track(sum(deltas[layer]!, 0) as NDArrayCore));
					for (let i = 0; i < weight.length; i++)
						totals[layer * 2]![i] = totals[layer * 2]![i]! + weight[i]!;
					for (let i = 0; i < bias.length; i++)
						totals[layer * 2 + 1]![i] = totals[layer * 2 + 1]![i]! + bias[i]!;
				}
				totalLoss += lossSum;
				if (task.liveStatistics) {
					const predictions = toFloat64(output);
					if (task.mode === 'classification') {
						let correct = 0;
						for (let row = 0; row < rows; row++) {
							let predicted = 0;
							if (task.binaryClassification)
								predicted = predictions[row]! > 0.5 ? 1 : 0;
							else
								for (let column = 1; column < task.targetCount; column++)
									if (
										predictions[row * task.targetCount + column]! >
										predictions[row * task.targetCount + predicted]!
									)
										predicted = column;
							if (predicted === targets[row]) correct++;
						}
						statistics[0] = statistics[0]! + correct;
					} else {
						const sse = new Float64Array(task.targetCount);
						for (let row = 0; row < rows; row++)
							for (let column = 0; column < task.targetCount; column++) {
								const index = row * task.targetCount + column;
								const residual = predictions[index]! - targets[index]!;
								sse[column] = sse[column]! + residual * residual;
							}
						for (let i = 0; i < sse.length; i++)
							statistics[i] = statistics[i]! + sse[i]!;
					}
				}
			} finally {
				scope.dispose();
			}
		}
		return pack([
			...totals,
			new Float64Array([totalLoss]),
			...(task.liveStatistics ? [statistics] : [])
		]);
	} finally {
		callScope.dispose();
	}
}

/**
 * Reduce worker gradients and apply the backend-neutral proximal SGD update.
 *
 * The operation uses `theta' = S(theta - eta (g + lambda2 theta), eta lambda1)`,
 * where `S` is soft thresholding and parameters marked unregularized omit both penalties.
 * Gradient shards already contain the objective's normalization; `lossDivisor` applies only
 * to the accumulated reporting loss.
 *
 * @param task - Parameter state, ordered gradient partials, and update hyperparameters.
 * @returns Updated parameters followed by the reduced mean loss.
 * @throws {Error} If dimensions, update rates, or parameter indices are invalid.
 * @example
 * ```ts
 * const updated = optimizerUpdate({
 *   kind: 'optimizer-update', state: new Float64Array([1]),
 *   partials: [new Float64Array([0.5, 1])], parameterCount: 1,
 *   learningRate: 0.1, lossDivisor: 1, l1Rate: 0, l2Rate: 0,
 * });
 * ```
 */
function optimizerUpdate(task: Extract<WorkerTask, { kind: 'optimizer-update' }>): Float64Array {
	const { state, partials, parameterCount, learningRate, lossDivisor, l1Rate, l2Rate } = task;
	if (
		!Number.isSafeInteger(parameterCount) ||
		parameterCount < 1 ||
		state.length !== parameterCount ||
		partials.length < 1 ||
		!Number.isFinite(learningRate) ||
		learningRate <= 0 ||
		!Number.isFinite(lossDivisor) ||
		lossDivisor <= 0 ||
		!Number.isFinite(l1Rate) ||
		l1Rate < 0 ||
		!Number.isFinite(l2Rate) ||
		l2Rate < 0
	)
		throw new Error('Optimizer update configuration is invalid.');
	if (!state.every(Number.isFinite)) throw new Error('Optimizer state must be finite.');
	const excluded = task.unregularizedParameters ?? new Uint32Array();
	for (const index of excluded)
		if (index >= parameterCount)
			throw new Error('Optimizer unregularized parameter index is invalid.');

	const scope = new TemporaryScope();
	try {
		const gradientRows: NDArrayCore[] = [];
		const losses = new Float64Array(partials.length);
		for (let index = 0; index < partials.length; index += 1) {
			checkCancellation();
			const partial = partials[index]!;
			if (partial.length !== parameterCount + 1)
				throw new Error('Optimizer gradient partial has invalid dimensions.');
			if (!partial.every(Number.isFinite))
				throw new Error('Optimizer gradient partials must be finite.');
			gradientRows.push(
				scope.track(
					reshape(vector(partial.subarray(0, parameterCount)), [
						1,
						parameterCount
					]) as NDArrayCore
				)
			);
			losses[index] = partial[parameterCount]!;
		}
		const gradients = toFloat64(
			scope.track(
				sum(scope.track(concatenate(gradientRows, 0) as NDArrayCore), 0) as NDArrayCore
			)
		);
		const regularizationMask = new Float64Array(parameterCount).fill(1);
		for (const index of excluded) regularizationMask[index] = 0;
		const mask = vector(regularizationMask);
		const parameters = vector(state);
		const regularizedGradient = scope.track(
			add(
				vector(gradients),
				scope.track(
					multiply(
						scope.track(multiply(parameters, mask) as NDArrayCore),
						l2Rate
					) as NDArrayCore
				)
			) as NDArrayCore
		);
		const candidate = scope.track(
			subtract(
				parameters,
				scope.track(multiply(regularizedGradient, learningRate) as NDArrayCore)
			) as NDArrayCore
		);
		let updated = candidate;
		if (l1Rate > 0) {
			const threshold = scope.track(multiply(mask, learningRate * l1Rate) as NDArrayCore);
			const shrunkMagnitude = scope.track(
				maximum(
					scope.track(
						subtract(
							scope.track(absolute(candidate) as NDArrayCore),
							threshold
						) as NDArrayCore
					),
					0
				) as NDArrayCore
			);
			updated = scope.track(
				where(
					scope.track(greater(candidate, 0) as NDArrayCore),
					shrunkMagnitude,
					scope.track(
						where(
							scope.track(less(candidate, 0) as NDArrayCore),
							scope.track(negative(shrunkMagnitude) as NDArrayCore),
							scope.track(zeros([parameterCount]) as NDArrayCore)
						) as NDArrayCore
					)
				) as NDArrayCore
			);
		}
		const meanLoss = scalar(scope.track(sum(vector(losses)) as NDArrayCore)) / lossDivisor;
		return pack([toFloat64(updated), new Float64Array([meanLoss])]);
	} finally {
		scope.dispose();
	}
}

/** Reduce shard gradients and apply one deterministic Adam update. */
function adamUpdate(task: Extract<WorkerTask, { kind: 'adam-update' }>): Float64Array {
	const {
		state,
		partials,
		parameterCount,
		learningRate,
		lossDivisor,
		l1Rate,
		l2Rate,
		firstMoment,
		secondMoment,
		step
	} = task;
	if (
		state.length !== parameterCount ||
		firstMoment.length !== parameterCount ||
		secondMoment.length !== parameterCount ||
		partials.length === 0 ||
		!Number.isSafeInteger(step) ||
		step < 1 ||
		!Number.isFinite(learningRate) ||
		learningRate <= 0 ||
		!Number.isFinite(lossDivisor) ||
		lossDivisor <= 0 ||
		l1Rate < 0 ||
		l2Rate < 0
	)
		throw new Error('Adam update configuration is invalid.');
	const excluded = new Uint8Array(parameterCount);
	for (const index of task.unregularizedParameters ?? []) {
		if (index >= parameterCount)
			throw new Error('Adam unregularized parameter index is invalid.');
		excluded[index] = 1;
	}
	const gradient = new Float64Array(parameterCount);
	let loss = 0;
	for (const partial of partials) {
		checkCancellation();
		if (partial.length !== parameterCount + 1 || !partial.every(Number.isFinite))
			throw new Error('Adam gradient partial has invalid dimensions or values.');
		for (let index = 0; index < parameterCount; index += 1)
			gradient[index] = gradient[index]! + partial[index]!;
		loss += partial[parameterCount]!;
	}
	const beta1 = 0.9;
	const beta2 = 0.999;
	const epsilon = 1e-8;
	const firstCorrection = 1 - beta1 ** step;
	const secondCorrection = 1 - beta2 ** step;
	const updated = new Float64Array(parameterCount);
	const nextFirst = new Float64Array(parameterCount);
	const nextSecond = new Float64Array(parameterCount);
	for (let index = 0; index < parameterCount; index += 1) {
		if ((index & 1023) === 0) checkCancellation();
		const regularizedGradient =
			gradient[index]! + (excluded[index] ? 0 : l2Rate * state[index]!);
		nextFirst[index] = beta1 * firstMoment[index]! + (1 - beta1) * regularizedGradient;
		nextSecond[index] = beta2 * secondMoment[index]! + (1 - beta2) * regularizedGradient ** 2;
		const firstHat = nextFirst[index]! / firstCorrection;
		const secondHat = nextSecond[index]! / secondCorrection;
		let value = state[index]! - (learningRate * firstHat) / (Math.sqrt(secondHat) + epsilon);
		if (!excluded[index] && l1Rate > 0) {
			const threshold = learningRate * l1Rate;
			value = Math.sign(value) * Math.max(0, Math.abs(value) - threshold);
		}
		updated[index] = value;
	}
	return pack([updated, new Float64Array([loss / lossDivisor]), nextFirst, nextSecond]);
}

const LOGISTIC_LBFGS_HISTORY = 10;
const LOGISTIC_LINE_SEARCH_STEPS = 20;
/** Armijo sufficient-decrease coefficient `c1` of the logistic L-BFGS line search. */
const LOGISTIC_ARMIJO_COEFFICIENT = 1e-4;
/** Relative loss rounding allowance of the approximate Armijo test. */
const LOGISTIC_LINE_SEARCH_ROUNDING = 1e-10;

/**
 * Decides whether an L-BFGS line-search trial is acceptable.
 *
 * A trial passes the exact Armijo test
 * `f_t <= f_0 + c1 * t * phi'(0)`, or the approximate test of Hager and Zhang
 * (SIAM J. Optim. 16(1), 2005, section 4):
 * `f_t <= f_0 + eps * max(1, |f_0|)` and `phi'(t) <= (2 * c1 - 1) * phi'(0)`.
 * The approximate test uses slopes, which keep their relative precision where
 * Float64 loss differences cancel near the optimum.
 *
 * @internal
 * @param currentLoss - Loss `f_0` at the current iterate (finite).
 * @param directionalDerivative - Slope `phi'(0)` along the direction (negative).
 * @param rate - Trial step length `t > 0`.
 * @param candidateLoss - Loss `f_t` at the trial point.
 * @param candidateDirectionalDerivative - Slope `phi'(t)` at the trial point.
 * @returns `true` when the trial is acceptable. A `NaN` candidate loss is rejected.
 * @throws Never throws.
 * @example
 * lbfgsTrialAcceptable(1, -1, 1, 1 - 1e-3, 10); // true
 */
export function lbfgsTrialAcceptable(
	currentLoss: number,
	directionalDerivative: number,
	rate: number,
	candidateLoss: number,
	candidateDirectionalDerivative: number
): boolean {
	const exact =
		candidateLoss <= currentLoss + LOGISTIC_ARMIJO_COEFFICIENT * rate * directionalDerivative;
	if (exact) return true;
	return (
		candidateLoss <=
			currentLoss + LOGISTIC_LINE_SEARCH_ROUNDING * Math.max(1, Math.abs(currentLoss)) &&
		candidateDirectionalDerivative <=
			(2 * LOGISTIC_ARMIJO_COEFFICIENT - 1) * directionalDerivative
	);
}

function logisticLbfgsStep(
	task: Extract<WorkerTask, { kind: 'logistic-lbfgs-step' }>
): Float64Array {
	const parameterCount = task.outputs * (task.columns + 1);
	if (
		task.state.length !== parameterCount ||
		task.historyS.length !== LOGISTIC_LBFGS_HISTORY * parameterCount ||
		task.historyY.length !== LOGISTIC_LBFGS_HISTORY * parameterCount ||
		task.historyRho.length !== LOGISTIC_LBFGS_HISTORY ||
		task.historyCount < 0 ||
		task.historyCount > LOGISTIC_LBFGS_HISTORY ||
		task.features.length !== task.rows * task.columns ||
		task.targets.length !== task.rows * task.outputs ||
		task.sampleWeights.length !== task.rows * task.outputs
	)
		throw new Error('L-BFGS task dimensions are invalid.');
	const evaluate = (candidateState: Float64Array) =>
		task.objective === 'multinomial'
			? softmaxObjectiveGradient(task, candidateState, task.l2Rate, 0)
			: logisticObjectiveGradient(task, candidateState, task.l2Rate, 0);
	const current = task.state.slice();
	const evaluated = evaluate(current);
	const direction = lbfgsDirection(
		evaluated.gradient,
		task.historyS,
		task.historyY,
		task.historyRho,
		task.historyCount
	);
	let directionalDerivative = dotArray(evaluated.gradient, direction);
	if (!(directionalDerivative < 0)) {
		const negated = negative(vector(evaluated.gradient)) as NDArrayCore;
		try {
			direction.set(toFloat64(negated));
		} finally {
			negated.dispose();
		}
		directionalDerivative = -dotArray(evaluated.gradient, evaluated.gradient);
	}
	let accepted: Float64Array = current;
	let acceptedEvaluation = evaluated;
	let acceptedStep = false;
	let rate = 1;
	for (let attempt = 0; attempt < LOGISTIC_LINE_SEARCH_STEPS; attempt += 1) {
		checkCancellation();
		const scope = new TemporaryScope();
		let candidate: Float64Array;
		try {
			candidate = toFloat64(
				scope.track(
					add(
						vector(current),
						scope.track(multiply(vector(direction), rate) as NDArrayCore)
					) as NDArrayCore
				)
			);
		} finally {
			scope.dispose();
		}
		const candidateEvaluation = evaluate(candidate);
		if (
			lbfgsTrialAcceptable(
				evaluated.loss,
				directionalDerivative,
				rate,
				candidateEvaluation.loss,
				dotArray(candidateEvaluation.gradient, direction)
			)
		) {
			accepted = candidate;
			acceptedEvaluation = candidateEvaluation;
			acceptedStep = true;
			break;
		}
		rate *= 0.5;
	}
	const nextS = task.historyS.slice();
	const nextY = task.historyY.slice();
	const nextRho = task.historyRho.slice();
	let count = task.historyCount;
	const scope = new TemporaryScope();
	try {
		const s = toFloat64(
			scope.track(subtract(vector(accepted), vector(current)) as NDArrayCore)
		);
		const y = toFloat64(
			scope.track(
				subtract(
					vector(acceptedEvaluation.gradient),
					vector(evaluated.gradient)
				) as NDArrayCore
			)
		);
		const ys = dotArray(y, s);
		if (ys > 1e-12) {
			if (count === LOGISTIC_LBFGS_HISTORY) {
				nextS.copyWithin(0, parameterCount);
				nextY.copyWithin(0, parameterCount);
				nextRho.copyWithin(0, 1);
				count -= 1;
			}
			nextS.set(s, count * parameterCount);
			nextY.set(y, count * parameterCount);
			nextRho[count] = 1 / ys;
			count += 1;
		}
		const gradientInfinityNorm = scalar(
			scope.track(
				max(
					scope.track(absolute(vector(acceptedEvaluation.gradient)) as NDArrayCore)
				) as NDArrayCore
			)
		);
		return pack([
			accepted,
			new Float64Array([acceptedEvaluation.loss, gradientInfinityNorm, count]),
			acceptedEvaluation.gradient,
			nextS,
			nextY,
			nextRho,
			new Float64Array([acceptedStep ? 1 : 0])
		]);
	} finally {
		scope.dispose();
	}
}

function lbfgsDirection(
	gradient: Float64Array,
	historyS: Float64Array,
	historyY: Float64Array,
	historyRho: Float64Array,
	historyCount: number
): Float64Array {
	let q = vector(gradient.slice());
	try {
		const alphas = new Float64Array(historyCount);
		for (let item = historyCount - 1; item >= 0; item -= 1) {
			const start = item * gradient.length;
			const rho = historyRho[item]!;
			const historySRow = historyS.subarray(start, start + gradient.length);
			const historyYRow = historyY.subarray(start, start + gradient.length);
			const sy = dotArray(historySRow, toFloat64(q));
			alphas[item] = rho * sy;
			const term = multiply(vector(historyYRow), alphas[item]!) as NDArrayCore;
			let next: NDArrayCore;
			try {
				next = subtract(q, term) as NDArrayCore;
			} finally {
				term.dispose();
			}
			q.dispose();
			q = next;
		}
		let scale = 1;
		if (historyCount > 0) {
			const last = (historyCount - 1) * gradient.length;
			const sy = dotArray(
				historyS.subarray(last, last + gradient.length),
				historyY.subarray(last, last + gradient.length)
			);
			const yy = dotArray(
				historyY.subarray(last, last + gradient.length),
				historyY.subarray(last, last + gradient.length)
			);
			if (yy > 0) scale = sy / yy;
		}
		const scaled = multiply(q, scale) as NDArrayCore;
		q.dispose();
		q = scaled;
		for (let item = 0; item < historyCount; item += 1) {
			const start = item * gradient.length;
			const historySRow = historyS.subarray(start, start + gradient.length);
			const historyYRow = historyY.subarray(start, start + gradient.length);
			const yq = dotArray(historyYRow, toFloat64(q));
			const beta = historyRho[item]! * yq;
			const term = multiply(vector(historySRow), alphas[item]! - beta) as NDArrayCore;
			let next: NDArrayCore;
			try {
				next = add(q, term) as NDArrayCore;
			} finally {
				term.dispose();
			}
			q.dispose();
			q = next;
		}
		const result = negative(q) as NDArrayCore;
		try {
			return toFloat64(result);
		} finally {
			result.dispose();
		}
	} finally {
		q.dispose();
	}
}

function logisticCoordinateSweep(
	task: Extract<WorkerTask, { kind: 'logistic-coordinate-sweep' }>
): Float64Array {
	if (task.objective === 'multinomial') return softmaxCoordinateSweep(task);
	const parameterCount = task.outputs * (task.columns + 1);
	if (
		task.state.length !== parameterCount ||
		task.features.length !== task.rows * task.columns ||
		task.targets.length !== task.rows * task.outputs ||
		task.sampleWeights.length !== task.rows * task.outputs ||
		task.normalizers.length !== task.outputs
	)
		throw new Error('Coordinate-descent task dimensions are invalid.');
	const state = task.state.slice();
	const X = matrix(task.features, task.rows, task.columns);
	for (let output = 0; output < task.outputs; output += 1) {
		const outputScope = new TemporaryScope();
		try {
			const offset = output * (task.columns + 1);
			const targets = outputColumnVector(task.targets, task.rows, task.outputs, output);
			const weights = outputScope.track(
				divide(
					outputColumnVector(task.sampleWeights, task.rows, task.outputs, output),
					task.normalizers[output]!
				) as NDArrayCore
			);
			const coefficients = vector(state.subarray(offset, offset + task.columns));
			let scores = outputScope.track(
				add(
					outputScope.track(matvec(X, coefficients) as NDArrayCore),
					state[offset + task.columns]!
				) as NDArrayCore
			);
			for (
				let coordinate = 0;
				coordinate < task.columns + (task.fitIntercept ? 1 : 0);
				coordinate += 1
			) {
				checkCancellation();
				const scope = new TemporaryScope();
				try {
					const isBias = coordinate === task.columns;
					const regularized = !isBias;
					const feature = scope.track(
						isBias
							? (ones([task.rows]) as NDArrayCore)
							: (X.slice(':', String(coordinate)) as NDArrayCore)
					);
					const residual = scope.track(
						multiply(
							scope.track(
								subtract(
									scope.track(logisticProbabilities(scores)),
									targets
								) as NDArrayCore
							),
							weights
						) as NDArrayCore
					);
					const oldValue = isBias
						? state[offset + task.columns]!
						: Number(coefficients.iget(coordinate));
					const featureCopy = vector(toFloat64(feature));
					let gradient = scalar(
						scope.track(
							sum(
								scope.track(multiply(residual, featureCopy) as NDArrayCore)
							) as NDArrayCore
						)
					);
					if (regularized) gradient += task.l2Rate * oldValue;
					const curvature =
						0.25 *
							scalar(
								scope.track(
									sum(
										scope.track(
											multiply(
												weights,
												scope.track(square(feature) as NDArrayCore)
											) as NDArrayCore
										)
									) as NDArrayCore
								)
							) +
						(regularized ? task.l2Rate : 0) +
						1e-12;
					let nextValue = oldValue - gradient / curvature;
					if (regularized && task.l1Rate > 0)
						nextValue =
							Math.sign(nextValue) *
							Math.max(0, Math.abs(nextValue) - task.l1Rate / curvature);
					if (isBias) state[offset + task.columns] = nextValue;
					else coefficients.iset(coordinate, nextValue);
					const nextScores = outputScope.track(
						add(
							scores,
							scope.track(multiply(feature, nextValue - oldValue) as NDArrayCore)
						) as NDArrayCore
					);
					scores.dispose();
					scores = nextScores;
				} finally {
					scope.dispose();
				}
			}
		} finally {
			outputScope.dispose();
		}
	}
	const evaluated = logisticObjectiveGradient(task, state, task.l2Rate, task.l1Rate);
	let maxKkt = 0;
	for (let output = 0; output < task.outputs; output += 1) {
		const offset = output * (task.columns + 1);
		for (let column = 0; column < task.columns; column++) {
			const coefficient = state[offset + column]!;
			const gradient = evaluated.gradient[offset + column]!;
			const violation =
				Math.abs(coefficient) > 1e-12
					? Math.abs(gradient + Math.sign(coefficient) * task.l1Rate)
					: Math.max(0, Math.abs(gradient) - task.l1Rate);
			maxKkt = Math.max(maxKkt, violation);
		}
		if (task.fitIntercept)
			maxKkt = Math.max(maxKkt, Math.abs(evaluated.gradient[offset + task.columns]!));
	}
	return pack([state, new Float64Array([evaluated.loss, maxKkt])]);
}

/** @internal Evaluate the reference logistic objective and gradient. */
export function logisticObjectiveGradient(
	task: {
		readonly rows: number;
		readonly columns: number;
		readonly outputs: number;
		readonly features: Float64Array;
		readonly targets: Float64Array;
		readonly sampleWeights: Float64Array;
		readonly normalizers: Float64Array;
		readonly fitIntercept: boolean;
	},
	state: Float64Array,
	l2Rate: number,
	l1Rate: number
): { loss: number; gradient: Float64Array } {
	const gradient = new Float64Array(task.outputs * (task.columns + 1));
	let loss = 0;
	for (let output = 0; output < task.outputs; output += 1) {
		const offset = output * (task.columns + 1);
		checkCancellation();
		const coefficients = vector(state.subarray(offset, offset + task.columns));
		for (const { start, end } of rowChunks(task.rows, task.columns)) {
			checkCancellation();
			const scope = new TemporaryScope();
			try {
				const rows = end - start;
				const X = matrix(
					task.features.subarray(start * task.columns, end * task.columns),
					rows,
					task.columns
				);
				const Xt = scope.track(transpose(X) as NDArrayCore);
				const targets = outputColumnVector(
					task.targets.subarray(start * task.outputs, end * task.outputs),
					rows,
					task.outputs,
					output
				);
				const weights = scope.track(
					divide(
						outputColumnVector(
							task.sampleWeights.subarray(start * task.outputs, end * task.outputs),
							rows,
							task.outputs,
							output
						),
						task.normalizers[output]!
					) as NDArrayCore
				);
				const scores = scope.track(
					add(
						scope.track(matvec(X, coefficients) as NDArrayCore),
						state[offset + task.columns]!
					) as NDArrayCore
				);
				const rowLoss = scope.track(
					add(
						scope.track(
							subtract(
								scope.track(maximum(scores, 0) as NDArrayCore),
								scope.track(multiply(scores, targets) as NDArrayCore)
							) as NDArrayCore
						),
						scope.track(
							log1p(
								scope.track(
									exp(
										scope.track(
											negative(
												scope.track(absolute(scores) as NDArrayCore)
											) as NDArrayCore
										)
									) as NDArrayCore
								)
							) as NDArrayCore
						)
					) as NDArrayCore
				);
				loss += scalar(
					scope.track(
						sum(scope.track(multiply(rowLoss, weights) as NDArrayCore)) as NDArrayCore
					)
				);
				const residual = scope.track(
					multiply(
						scope.track(
							subtract(
								scope.track(logisticProbabilities(scores)),
								targets
							) as NDArrayCore
						),
						weights
					) as NDArrayCore
				);
				const weightGradient = toFloat64(scope.track(matvec(Xt, residual) as NDArrayCore));
				for (let i = 0; i < task.columns; i++)
					gradient[offset + i] = gradient[offset + i]! + weightGradient[i]!;
				if (task.fitIntercept)
					gradient[offset + task.columns] =
						gradient[offset + task.columns]! +
						scalar(scope.track(sum(residual) as NDArrayCore));
			} finally {
				scope.dispose();
			}
		}
		const scope = new TemporaryScope();
		try {
			for (let i = 0; i < task.columns; i++)
				gradient[offset + i] = gradient[offset + i]! + state[offset + i]! * l2Rate;
			loss +=
				0.5 *
					l2Rate *
					scalar(
						scope.track(
							sum(scope.track(square(coefficients) as NDArrayCore)) as NDArrayCore
						)
					) +
				l1Rate *
					scalar(
						scope.track(
							sum(scope.track(absolute(coefficients) as NDArrayCore)) as NDArrayCore
						)
					);
		} finally {
			scope.dispose();
		}
	}
	return { loss, gradient };
}

const MULTINOMIAL_ENCODING_ERROR = 'Multinomial logistic task encoding is invalid.';
const SOFTMAX_DIMENSION_ERROR = 'Softmax gradient task dimensions are invalid.';

interface SoftmaxEncodingTask {
	readonly rows: number;
	readonly columns: number;
	readonly outputs: number;
	readonly features: Float64Array;
	readonly targets: Float64Array;
	readonly sampleWeights: Float64Array;
	readonly normalizers: Float64Array;
}

/** Decode and validate the one-hot / repeated-weight multinomial task encoding. */
function decodeSoftmaxEncoding(task: SoftmaxEncodingTask): {
	labels: Int32Array;
	rowWeights: Float64Array;
} {
	const { rows, outputs } = task;
	if (task.normalizers.length !== outputs) throw new Error(MULTINOMIAL_ENCODING_ERROR);
	const normalizer = task.normalizers[0]!;
	if (!(Number.isFinite(normalizer) && normalizer > 0))
		throw new Error(MULTINOMIAL_ENCODING_ERROR);
	for (let k = 1; k < outputs; k += 1)
		if (task.normalizers[k] !== normalizer) throw new Error(MULTINOMIAL_ENCODING_ERROR);
	const labels = new Int32Array(rows);
	const rowWeights = new Float64Array(rows);
	for (let i = 0; i < rows; i += 1) {
		const base = i * outputs;
		let label = -1;
		const weight = task.sampleWeights[base]!;
		for (let k = 0; k < outputs; k += 1) {
			const target = task.targets[base + k]!;
			if (target === 1) {
				if (label !== -1) throw new Error(MULTINOMIAL_ENCODING_ERROR);
				label = k;
			} else if (target !== 0) throw new Error(MULTINOMIAL_ENCODING_ERROR);
			if (task.sampleWeights[base + k] !== weight)
				throw new Error(MULTINOMIAL_ENCODING_ERROR);
		}
		if (label === -1) throw new Error(MULTINOMIAL_ENCODING_ERROR);
		labels[i] = label;
		rowWeights[i] = weight / normalizer;
	}
	return { labels, rowWeights };
}

/**
 * Softmax of one row of logits into `probabilities` with the row-maximum shift.
 *
 * @returns `log(Z) + max`, the log-sum-exp of the logits.
 */
function softmaxRow(
	logits: Float64Array,
	offset: number,
	count: number,
	out: Float64Array
): number {
	let maximum = -Infinity;
	for (let k = 0; k < count; k += 1) maximum = Math.max(maximum, logits[offset + k]!);
	let total = 0;
	for (let k = 0; k < count; k += 1) {
		const value = Math.exp(logits[offset + k]! - maximum);
		out[k] = value;
		total += value;
	}
	for (let k = 0; k < count; k += 1) out[k] = out[k]! / total;
	return Math.log(total) + maximum;
}

/** Row logits `z_ik = b_k + sum_j W_kj x_ij` (intercept first, ascending `j`). */
function softmaxLogits(
	features: Float64Array,
	row: number,
	columns: number,
	count: number,
	weights: (k: number, j: number) => number,
	bias: (k: number) => number,
	out: Float64Array
): void {
	for (let k = 0; k < count; k += 1) {
		let score = bias(k);
		for (let j = 0; j < columns; j += 1) score += weights(k, j) * features[row * columns + j]!;
		out[k] = score;
	}
}

/** Data-term loss and gradient for head-major weights `[K][C]` and biases `[K]`. */
function softmaxDataTerm(
	task: SoftmaxEncodingTask,
	weights: Float64Array,
	biases: Float64Array
): { loss: number; weightGradient: Float64Array; biasGradient: Float64Array } {
	const { rows, columns, outputs } = task;
	const { labels, rowWeights } = decodeSoftmaxEncoding(task);
	const weightGradient = new Float64Array(outputs * columns);
	const biasGradient = new Float64Array(outputs);
	const logits = new Float64Array(outputs);
	const probabilities = new Float64Array(outputs);
	let loss = 0;
	for (let i = 0; i < rows; i += 1) {
		if ((i & 255) === 0) checkCancellation();
		softmaxLogits(
			task.features,
			i,
			columns,
			outputs,
			(k, j) => weights[k * columns + j]!,
			(k) => biases[k]!,
			logits
		);
		const logSumExp = softmaxRow(logits, 0, outputs, probabilities);
		const omega = rowWeights[i]!;
		const label = labels[i]!;
		loss += omega * (logSumExp - logits[label]!);
		for (let k = 0; k < outputs; k += 1) {
			const residual = omega * (probabilities[k]! - (k === label ? 1 : 0));
			biasGradient[k] = biasGradient[k]! + residual;
			const base = k * columns;
			for (let j = 0; j < columns; j += 1)
				weightGradient[base + j] =
					weightGradient[base + j]! + residual * task.features[i * columns + j]!;
		}
	}
	return { loss, weightGradient, biasGradient };
}

function checkSoftmaxDimensions(task: SoftmaxEncodingTask): void {
	if (
		task.features.length !== task.rows * task.columns ||
		task.targets.length !== task.rows * task.outputs ||
		task.sampleWeights.length !== task.rows * task.outputs
	)
		throw new Error(SOFTMAX_DIMENSION_ERROR);
}

/** Multinomial data-term gradient in the `logistic-gradient` output layout. */
function softmaxGradient(task: Extract<WorkerTask, { kind: 'softmax-gradient' }>): Float64Array {
	if (task.weights.length !== task.outputs * task.columns || task.biases.length !== task.outputs)
		throw new Error(SOFTMAX_DIMENSION_ERROR);
	checkSoftmaxDimensions(task);
	const { loss, weightGradient, biasGradient } = softmaxDataTerm(task, task.weights, task.biases);
	const stride = task.columns + 2;
	const output = new Float64Array(task.outputs * stride);
	for (let k = 0; k < task.outputs; k += 1) {
		output.set(weightGradient.subarray(k * task.columns, (k + 1) * task.columns), k * stride);
		output[k * stride + task.columns] = biasGradient[k]!;
	}
	output[task.columns + 1] = loss;
	return output;
}

/**
 * @internal Evaluate the multinomial objective `J` and its penalised smooth gradient.
 *
 * `J` is the weighted mean cross-entropy plus `0.5 * l2Rate * ||W||_F^2 + l1Rate * ||W||_1`
 * with unpenalised intercepts. The gradient adds `l2Rate * W` to the data term and has no L1 term.
 */
export function softmaxObjectiveGradient(
	task: SoftmaxEncodingTask & { readonly fitIntercept: boolean },
	state: Float64Array,
	l2Rate: number,
	l1Rate: number
): { loss: number; gradient: Float64Array } {
	const { columns, outputs } = task;
	const stride = columns + 1;
	if (state.length !== outputs * stride) throw new Error(SOFTMAX_DIMENSION_ERROR);
	checkSoftmaxDimensions(task);
	const weights = new Float64Array(outputs * columns);
	const biases = new Float64Array(outputs);
	for (let k = 0; k < outputs; k += 1) {
		weights.set(state.subarray(k * stride, k * stride + columns), k * columns);
		biases[k] = state[k * stride + columns]!;
	}
	const data = softmaxDataTerm(task, weights, biases);
	const gradient = new Float64Array(outputs * stride);
	let loss = data.loss;
	let squares = 0;
	let magnitudes = 0;
	for (let k = 0; k < outputs; k += 1) {
		for (let j = 0; j < columns; j += 1) {
			const value = weights[k * columns + j]!;
			gradient[k * stride + j] = data.weightGradient[k * columns + j]! + l2Rate * value;
			squares += value * value;
			magnitudes += Math.abs(value);
		}
		if (task.fitIntercept) gradient[k * stride + columns] = data.biasGradient[k]!;
	}
	loss += 0.5 * l2Rate * squares + l1Rate * magnitudes;
	return { loss, gradient };
}

/** One cyclic proximal-Newton coordinate sweep for the multinomial objective. */
function softmaxCoordinateSweep(
	task: Extract<WorkerTask, { kind: 'logistic-coordinate-sweep' }>
): Float64Array {
	const { rows, columns, outputs } = task;
	const stride = columns + 1;
	if (task.state.length !== outputs * stride) throw new Error(SOFTMAX_DIMENSION_ERROR);
	checkSoftmaxDimensions(task);
	const { labels, rowWeights } = decodeSoftmaxEncoding(task);
	const state = task.state.slice();
	const logits = new Float64Array(rows * outputs);
	for (let i = 0; i < rows; i += 1)
		softmaxLogits(
			task.features,
			i,
			columns,
			outputs,
			(k, j) => state[k * stride + j]!,
			(k) => state[k * stride + columns]!,
			logits.subarray(i * outputs, (i + 1) * outputs)
		);
	const probabilities = new Float64Array(outputs);
	for (let k = 0; k < outputs; k += 1) {
		for (
			let coordinate = 0;
			coordinate < columns + (task.fitIntercept ? 1 : 0);
			coordinate += 1
		) {
			checkCancellation();
			const isBias = coordinate === columns;
			const regularized = !isBias;
			const index = k * stride + coordinate;
			const oldValue = state[index]!;
			let gradient = 0;
			let curvature = 0;
			for (let i = 0; i < rows; i += 1) {
				const x = isBias ? 1 : task.features[i * columns + coordinate]!;
				softmaxRow(logits, i * outputs, outputs, probabilities);
				const omega = rowWeights[i]!;
				gradient += omega * (probabilities[k]! - (labels[i] === k ? 1 : 0)) * x;
				curvature += omega * x * x;
			}
			if (regularized) gradient += task.l2Rate * oldValue;
			curvature = 0.25 * curvature + (regularized ? task.l2Rate : 0) + 1e-12;
			let nextValue = oldValue - gradient / curvature;
			if (regularized && task.l1Rate > 0)
				nextValue =
					Math.sign(nextValue) *
					Math.max(0, Math.abs(nextValue) - task.l1Rate / curvature);
			state[index] = nextValue;
			const delta = nextValue - oldValue;
			if (delta !== 0)
				for (let i = 0; i < rows; i += 1) {
					const x = isBias ? 1 : task.features[i * columns + coordinate]!;
					logits[i * outputs + k] = logits[i * outputs + k]! + delta * x;
				}
		}
	}
	const evaluated = softmaxObjectiveGradient(task, state, task.l2Rate, task.l1Rate);
	let maxKkt = 0;
	for (let k = 0; k < outputs; k += 1) {
		const offset = k * stride;
		for (let column = 0; column < columns; column += 1) {
			const coefficient = state[offset + column]!;
			const gradient = evaluated.gradient[offset + column]!;
			const violation =
				Math.abs(coefficient) > 1e-12
					? Math.abs(gradient + Math.sign(coefficient) * task.l1Rate)
					: Math.max(0, Math.abs(gradient) - task.l1Rate);
			maxKkt = Math.max(maxKkt, violation);
		}
		if (task.fitIntercept)
			maxKkt = Math.max(maxKkt, Math.abs(evaluated.gradient[offset + columns]!));
	}
	return pack([state, new Float64Array([evaluated.loss, maxKkt])]);
}

function logisticProbabilities(scores: NDArrayCore): NDArrayCore {
	const scope = new TemporaryScope();
	try {
		const neg = scope.track(negative(scores) as NDArrayCore);
		const exponent = scope.track(exp(neg) as NDArrayCore);
		return reciprocal(scope.track(add(exponent, 1) as NDArrayCore)) as NDArrayCore;
	} finally {
		scope.dispose();
	}
}

function dotArray(left: Float64Array, right: Float64Array): number {
	const scope = new TemporaryScope();
	try {
		return scalar(
			scope.track(
				sum(
					scope.track(multiply(vector(left), vector(right)) as NDArrayCore)
				) as NDArrayCore
			)
		);
	} finally {
		scope.dispose();
	}
}

function kmeansAssign(task: Extract<WorkerTask, { kind: 'kmeans-assign' }>): Float64Array {
	const centers = matrix(task.centers, task.clusters, task.columns);
	const values = Array.from({ length: task.clusters }, () => new Float64Array(task.columns));
	const counts = new Float64Array(task.clusters);
	const labelValues = new Float64Array(task.rows);
	const distanceValues = new Float64Array(task.rows);
	let inertia = 0;
	for (const { start, end } of rowChunks(task.rows, task.clusters * task.columns)) {
		checkCancellation();
		const scope = new TemporaryScope();
		try {
			const rows = end - start;
			const X = matrix(
				task.features.subarray(start * task.columns, end * task.columns),
				rows,
				task.columns
			);
			const labels = scope.track(nearestCenters(X, centers));
			const assigned = scope.track(take(centers, labels, 0) as NDArrayCore);
			const diff = scope.track(subtract(X, assigned) as NDArrayCore);
			const distances = scope.track(
				sum(scope.track(square(diff) as NDArrayCore), 1) as NDArrayCore
			);
			const chunkLabels = toFloat64(labels);
			const chunkDistances = toFloat64(distances);
			labelValues.set(chunkLabels, start);
			distanceValues.set(chunkDistances, start);
			for (let row = 0; row < rows; row++) {
				const label = chunkLabels[row]!;
				counts[label] = counts[label]! + 1;
				for (let column = 0; column < task.columns; column++)
					values[label]![column] =
						values[label]![column]! +
						task.features[(start + row) * task.columns + column]!;
				inertia += chunkDistances[row]!;
			}
		} finally {
			scope.dispose();
		}
	}
	const candidates = task.includeCandidates
		? Array.from(distanceValues)
				.map((distance, row) => ({ distance, row }))
				.sort((left, right) => right.distance - left.distance || left.row - right.row)
				.slice(0, Math.min(task.rows, task.clusters))
		: [];
	const farthest = new Float64Array(candidates.length * (task.columns + 2));
	for (let index = 0; index < candidates.length; index += 1) {
		const candidate = candidates[index]!;
		const offset = index * (task.columns + 2);
		farthest[offset] = candidate.distance;
		farthest[offset + 1] = task.rowOffset + candidate.row;
		farthest.set(
			task.features.subarray(
				candidate.row * task.columns,
				(candidate.row + 1) * task.columns
			),
			offset + 2
		);
	}
	return pack([...values, counts, new Float64Array([inertia]), labelValues, farthest]);
}

function kmeansInitialize(task: Extract<WorkerTask, { kind: 'kmeans-initialize' }>): Float64Array {
	// k-means++ chooses each center after updating distances to the previously selected center.
	const initialized = initializeKMeansPlusPlus(
		matrix(task.features, task.rows, task.columns),
		task.clusters,
		task.randomState
	);
	try {
		return pack([
			toFloat64(initialized.centers as NDArrayCore),
			new Float64Array([initialized.toleranceScale])
		]);
	} finally {
		(initialized.centers as NDArrayCore).dispose();
	}
}

function kmeansReduce(
	partials: readonly Float64Array[],
	shardRows: Uint32Array,
	centers: Float64Array,
	clusters: number,
	columns: number
): Float64Array {
	const sums = new Float64Array(clusters * columns);
	const counts = new Float64Array(clusters);
	let totalInertia = 0;
	const farthestCandidates: Array<{
		distance: number;
		row: number;
		values: Float64Array;
	}> = [];
	for (let partialIndex = 0; partialIndex < partials.length; partialIndex += 1) {
		const partial = partials[partialIndex]!;
		const rows = shardRows[partialIndex]!;
		checkCancellation();
		for (let index = 0; index < sums.length; index += 1)
			sums[index] = sums[index]! + partial[index]!;
		for (let cluster = 0; cluster < clusters; cluster += 1)
			counts[cluster] = counts[cluster]! + partial[sums.length + cluster]!;
		totalInertia += partial[sums.length + clusters]!;
		const candidateOffset = sums.length + clusters + 1 + rows;
		const candidateCount = Math.min(rows, clusters);
		for (let index = 0; index < candidateCount; index += 1) {
			const offset = candidateOffset + index * (columns + 2);
			farthestCandidates.push({
				distance: partial[offset]!,
				row: partial[offset + 1]!,
				values: partial.slice(offset + 2, offset + 2 + columns)
			});
		}
	}
	farthestCandidates.sort(
		(left, right) => right.distance - left.distance || left.row - right.row
	);
	const next = new Float64Array(centers);
	let nextCandidate = 0;
	for (let cluster = 0; cluster < clusters; cluster += 1) {
		if (counts[cluster] === 0) {
			const candidate = farthestCandidates[nextCandidate++];
			if (candidate) next.set(candidate.values, cluster * columns);
			continue;
		}
		for (let column = 0; column < columns; column += 1)
			next[cluster * columns + column] = sums[cluster * columns + column]! / counts[cluster]!;
	}
	const scope = new TemporaryScope();
	try {
		const difference = scope.track(subtract(vector(next), vector(centers)) as NDArrayCore);
		const squared = scope.track(square(difference) as NDArrayCore);
		const movement = Math.sqrt(scalar(scope.track(sum(squared) as NDArrayCore)));
		return pack([next, new Float64Array([totalInertia, movement])]);
	} finally {
		scope.dispose();
	}
}

function pcaMoments(features: Float64Array, rows: number, columns: number): Float64Array {
	const X = matrix(features, rows, columns);
	const scope = new TemporaryScope();
	try {
		return pack([
			toFloat64(scope.track(sum(X, 0) as NDArrayCore)),
			toFloat64(scope.track(sum(scope.track(square(X) as NDArrayCore), 0) as NDArrayCore))
		]);
	} finally {
		scope.dispose();
	}
}

function pcaPrepare(
	partials: readonly Float64Array[],
	rows: number,
	columns: number,
	scale: boolean
): Float64Array {
	let sums = vector(new Float64Array(columns));
	let squareSums = vector(new Float64Array(columns));
	const scope = new TemporaryScope();
	try {
		for (const partial of partials) {
			checkCancellation();
			const nextSums = add(sums, vector(partial.subarray(0, columns))) as NDArrayCore;
			sums.dispose();
			sums = nextSums;
			const nextSquares = add(
				squareSums,
				vector(partial.subarray(columns, columns * 2))
			) as NDArrayCore;
			squareSums.dispose();
			squareSums = nextSquares;
		}
		const meanValues = scope.track(divide(sums, rows) as NDArrayCore);
		let std: Float64Array<ArrayBufferLike> = new Float64Array(columns).fill(1);
		if (scale) {
			const variance = scope.track(
				divide(
					scope.track(
						subtract(
							squareSums,
							scope.track(
								multiply(
									scope.track(square(meanValues) as NDArrayCore),
									rows
								) as NDArrayCore
							)
						) as NDArrayCore
					),
					Math.max(1, rows - 1)
				) as NDArrayCore
			);
			std = toFloat64(
				scope.track(sqrt(scope.track(maximum(variance, 0) as NDArrayCore)) as NDArrayCore)
			);
			for (let index = 0; index < std.length; index += 1)
				std[index] = std[index]! <= 0 ? 1 : std[index]!;
		}
		return pack([toFloat64(meanValues), std]);
	} finally {
		sums.dispose();
		squareSums.dispose();
		scope.dispose();
	}
}

function pcaInput(
	features: Float64Array,
	rows: number,
	columns: number,
	meanValues: Float64Array,
	standardDeviation: Float64Array,
	center: boolean,
	scale: boolean
): NDArrayCore {
	const values = new Float64Array(features.length);
	for (let i = 0; i < values.length; i++) {
		let value = features[i]!;
		if (center) value -= meanValues[i % columns]!;
		if (scale) value /= standardDeviation[i % columns]!;
		values[i] = value;
	}
	return matrix(values, rows, columns);
}

function pcaCovariance(task: Extract<WorkerTask, { kind: 'pca-covariance' }>): Float64Array {
	const X = pcaInput(
		task.features,
		task.rows,
		task.columns,
		task.mean,
		task.standardDeviation,
		task.center,
		task.scale
	);
	const scope = new TemporaryScope();
	try {
		return toFloat64(
			scope.track(matmul(scope.track(transpose(X) as NDArrayCore), X) as NDArrayCore)
		);
	} finally {
		scope.dispose();
	}
}

function pcaDecompose(task: Extract<WorkerTask, { kind: 'pca-decompose' }>): Float64Array {
	let covariance = matrix(
		new Float64Array(task.columns * task.columns),
		task.columns,
		task.columns
	);
	const scope = new TemporaryScope();
	try {
		for (const partial of task.partials) {
			checkCancellation();
			const next = add(
				covariance,
				matrix(partial, task.columns, task.columns)
			) as NDArrayCore;
			covariance.dispose();
			covariance = next;
		}
		const normalized = divide(covariance, Math.max(1, task.rows - 1)) as NDArrayCore;
		covariance.dispose();
		covariance = normalized;
		const decomposition = linalg.eigh(covariance) as {
			w: NDArrayCore;
			v: NDArrayCore;
		};
		scope.track(decomposition.w);
		scope.track(decomposition.v);
		const sorted = Array.from({ length: decomposition.w.size }, (_, index) => ({
			index,
			value: Number(decomposition.w.iget(index))
		}))
			.sort((a, b) => b.value - a.value)
			.slice(0, task.components);
		const componentValues = new Float64Array(task.components * task.columns);
		const variances = new Float64Array(task.components);
		for (let component = 0; component < sorted.length; component += 1) {
			checkCancellation();
			variances[component] = Math.max(0, sorted[component]!.value);
			let pivot = 0;
			let pivotMagnitude = -1;
			for (let row = 0; row < task.columns; row += 1) {
				const value = Number(
					decomposition.v.iget(row * task.columns + sorted[component]!.index)
				);
				componentValues[component * task.columns + row] = value;
				if (Math.abs(value) > pivotMagnitude) {
					pivotMagnitude = Math.abs(value);
					pivot = row;
				}
			}
			if (componentValues[component * task.columns + pivot]! < 0)
				for (let row = 0; row < task.columns; row += 1)
					componentValues[component * task.columns + row] =
						-componentValues[component * task.columns + row]!;
		}
		let total = 0;
		for (let index = 0; index < decomposition.w.size; index += 1)
			total += Math.max(0, Number(decomposition.w.iget(index)));
		const ratios = Float64Array.from(variances, (value) => (total === 0 ? 0 : value / total));
		const ratioTotal = ratios.reduce((sumValue, value) => sumValue + value, 0);
		if (ratioTotal > 1)
			for (let index = 0; index < ratios.length; index += 1)
				ratios[index] = ratios[index]! / ratioTotal;
		const singular = Float64Array.from(variances, (value) =>
			Math.sqrt(value * Math.max(0, task.rows - 1))
		);
		const reportedMean = task.center ? task.mean : new Float64Array(task.columns);
		return pack([componentValues, variances, ratios, singular, reportedMean]);
	} finally {
		covariance.dispose();
		scope.dispose();
	}
}

function pcaTransform(task: Extract<WorkerTask, { kind: 'pca-transform' }>): Float64Array {
	const X = pcaInput(
		task.features,
		task.rows,
		task.columns,
		task.mean,
		task.standardDeviation,
		task.center,
		task.scale
	);
	const scope = new TemporaryScope();
	try {
		return toFloat64(
			scope.track(
				matmul(
					X,
					scope.track(
						transpose(
							matrix(task.components, task.componentCount, task.columns)
						) as NDArrayCore
					)
				) as NDArrayCore
			)
		);
	} finally {
		scope.dispose();
	}
}

function unpackMlpState(
	state: MLPStatePayload
): Array<{ weights: NDArrayCore; biases: NDArrayCore }> {
	const layers: Array<{ weights: NDArrayCore; biases: NDArrayCore }> = [];
	let offset = 0;
	for (let index = 0; index < state.layerSizes.length - 1; index += 1) {
		const input = state.layerSizes[index]!;
		const output = state.layerSizes[index + 1]!;
		layers.push({
			weights: matrix(
				state.parameters.subarray(offset, offset + input * output),
				input,
				output
			),
			biases: vector(
				state.parameters.subarray(offset + input * output, offset + input * output + output)
			)
		});
		offset += input * output + output;
	}
	return layers;
}

function parameterCount(layerSizes: readonly number[]): number {
	let count = 0;
	for (let index = 0; index < layerSizes.length - 1; index += 1)
		count += layerSizes[index]! * layerSizes[index + 1]! + layerSizes[index + 1]!;
	return count;
}

function activate(values: NDArrayCore, activation: ActivationFunction): NDArrayCore {
	switch (activation) {
		case 'identity':
			return values;
		case 'logistic': {
			const scope = new TemporaryScope();
			try {
				const neg = scope.track(negative(values) as NDArrayCore);
				const exponent = scope.track(exp(neg) as NDArrayCore);
				return reciprocal(scope.track(add(exponent, 1) as NDArrayCore)) as NDArrayCore;
			} finally {
				scope.dispose();
			}
		}
		case 'tanh':
			return tanh(values) as NDArrayCore;
		case 'relu':
			return maximum(values, 0) as NDArrayCore;
	}
}

function activationDerivative(
	values: NDArrayCore,
	activated: NDArrayCore,
	activation: ActivationFunction
): NDArrayCore {
	const scope = new TemporaryScope();
	try {
		if (activation === 'identity')
			return add(scope.track(multiply(values, 0) as NDArrayCore), 1) as NDArrayCore;
		if (activation === 'relu') {
			const condition = scope.track(
				greater(values, 0 as unknown as NDArrayCore) as NDArrayCore
			);
			const one = scope.track(ones([1]));
			const zero = scope.track(zeros([1]));
			return where(condition, one, zero) as NDArrayCore;
		}
		if (activation === 'logistic') {
			const neg = scope.track(negative(activated) as NDArrayCore);
			return multiply(activated, scope.track(add(neg, 1) as NDArrayCore)) as NDArrayCore;
		}
		const squared = scope.track(square(activated) as NDArrayCore);
		return add(scope.track(negative(squared) as NDArrayCore), 1) as NDArrayCore;
	} finally {
		scope.dispose();
	}
}

function softmax(values: NDArrayCore): NDArrayCore {
	const result = zeros([...values.shape]);
	try {
		const columns = values.shape[1]!;
		for (let row = 0; row < values.shape[0]!; row++) {
			let maximum = -Infinity;
			for (let column = 0; column < columns; column++)
				maximum = Math.max(maximum, Number(values.iget(row * columns + column)));
			let total = 0;
			for (let column = 0; column < columns; column++) {
				const index = row * columns + column;
				const value = Math.exp(Number(values.iget(index)) - maximum);
				result.iset(index, value);
				total += value;
			}
			for (let column = 0; column < columns; column++) {
				const index = row * columns + column;
				result.iset(index, Number(result.iget(index)) / total);
			}
		}
		return result;
	} catch (error) {
		result.dispose();
		throw error;
	}
}

function nearestCenters(X: NDArrayCore, centers: NDArrayCore): NDArrayCore {
	const rows = X.shape[0]!,
		columns = X.shape[1]!,
		clusters = centers.shape[0]!;
	const difference = new Float64Array(rows * clusters * columns);
	for (let row = 0; row < rows; row++)
		for (let cluster = 0; cluster < clusters; cluster++)
			for (let column = 0; column < columns; column++)
				difference[(row * clusters + cluster) * columns + column] =
					Number(X.get([row, column])) - Number(centers.get([cluster, column]));
	const input = NDArrayCore.fromStorage(
		new ArrayStorage(
			difference,
			[rows, clusters, columns],
			[clusters * columns, columns, 1],
			0,
			'float64'
		)
	);
	const scope = new TemporaryScope();
	try {
		const squared = scope.track(square(input) as NDArrayCore);
		return argmin(scope.track(sum(squared, 2) as NDArrayCore), 1) as NDArrayCore;
	} finally {
		scope.dispose();
	}
}

function matrix(data: Float64Array, rows: number, columns: number): NDArrayCore {
	return NDArrayCore.fromStorage(
		new ArrayStorage(data, [rows, columns], [columns, 1], 0, 'float64')
	);
}

function vector(data: Float64Array): NDArrayCore {
	return NDArrayCore.fromStorage(new ArrayStorage(data, [data.length], [1], 0, 'float64'));
}

function outputColumnVector(
	values: Float64Array,
	rows: number,
	outputs: number,
	output: number
): NDArrayCore {
	const column = new Float64Array(rows);
	for (let row = 0; row < rows; row += 1) column[row] = values[row * outputs + output]!;
	return vector(column);
}

function toFloat64(value: NDArrayCore): Float64Array {
	const copy = value.copy();
	try {
		return Float64Array.from(copy.data as ArrayLike<number>, Number);
	} finally {
		copy.dispose();
	}
}

function scalar(value: NDArrayCore | number | bigint): number {
	return typeof value === 'number' || typeof value === 'bigint'
		? Number(value)
		: Number(value.item());
}

function pack(values: readonly Float64Array[]): Float64Array {
	const output = new Float64Array(values.reduce((total, value) => total + value.length, 0));
	let offset = 0;
	for (const value of values) {
		output.set(value, offset);
		offset += value.length;
	}
	return output;
}

function seededRandom(seed?: number): () => number {
	if (seed === undefined) return Math.random;
	let state = Math.trunc(seed) >>> 0;
	return () => {
		state = (1664525 * state + 1013904223) >>> 0;
		return state / 2 ** 32;
	};
}

function checkCancellation(): void {
	if (cancellationCheck()) throw new Error('__WEB_ML_CANCELLED__');
}
