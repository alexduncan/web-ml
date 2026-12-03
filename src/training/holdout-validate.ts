import type { TabularOutputColumn } from './tabular-preprocessing';
import type { ClassificationLabel } from '../types';
import {
	classificationDiagnosticsFromIndices,
	MAX_DIAGNOSTIC_CLASSES,
	type ClassificationDiagnostics
} from '../metrics/diagnostics';
import {
	assertClassWeight,
	assertObservedPriors,
	assertOriginalClassOptions
} from './class-label-options';
import {
	allocateEvaluationFloat,
	evaluationAllocation,
	baselineEvaluationBlock,
	buildClassifierEvaluationResult,
	classificationPartitionReport,
	makeEvaluationBlock,
	validateClassifierEvaluation,
	type ClassificationEvaluationBlock,
	type ClassificationPartitionReport,
	type ClassifierEvaluationResult
} from './classifier-evaluation';
import {
	CrossValidationEventStream,
	extractEvaluationRows,
	type CrossValidationEvent,
	type CrossValidationRequestBase
} from './cross-validate';
import { indexedTrainingData, resolveClassLabels } from './cross-validation';
import { createAbortError, TrainingError } from './errors';
import {
	assertFittedModelHook,
	buildHookPreprocessing,
	invokeFittedModelHook,
	type FittedModelHook,
	type FittedModelPreprocessingContext
} from './fitted-model-hook';
import {
	assertPartitionRows,
	assertPartitionTargets,
	computePartitionKey,
	holdoutStep,
	partitionPlanForRequest,
	targetDigest,
	type HoldoutPartitionPlan
} from './partition-plan';
import { assertTabularOptions, type FittedTabularPreprocessor } from './tabular-preprocessing';
import { createTrainingClient, disposeHydratedResult } from './training-client';
import { HOLDOUT_ALGORITHMS, type NestedCVClassifier } from './supervised-algorithms';
import type { FittedModelFor, TrainingMetrics, TrainingRequestFor } from './types';

type HoldoutValidationRequestBase<A extends NestedCVClassifier> = {
	[K in A]: Omit<CrossValidationRequestBase<K>, 'scoring' | 'refit' | 'includeMetrics'> & {
		/** Return the evaluated training-partition fit as `result.fit`. Defaults to false. */
		readonly returnFit?: boolean;
	};
}[A];
/** Classifier request for a single held-out validation run. */
export type HoldoutValidationRequest<A extends NestedCVClassifier = NestedCVClassifier> =
	HoldoutValidationRequestBase<A> &
		(
			| {
					readonly testRatio: number;
					readonly randomState?: number;
					readonly partitions?: never;
			  }
			| {
					readonly testRatio?: never;
					readonly randomState?: never;
					readonly partitions: HoldoutPartitionPlan;
			  }
		);
/** Events emitted by a holdout run. */
export type HoldoutValidationEvent = Extract<
	CrossValidationEvent,
	{
		readonly type:
			'fold-start' | 'fold-progress' | 'fold-complete' | 'completed' | 'failed' | 'cancelled';
	}
>;
/** Caller-owned fit evaluated by `holdoutValidate`; dispose SVC models when finished. */
export interface HoldoutValidationFit<A extends NestedCVClassifier = NestedCVClassifier> {
	/** The hydrated model that produced the result's diagnostics and evaluation. */
	readonly model: FittedModelFor<A>;
	/** Page-side wall-clock milliseconds for the fit returned with `returnFit`, measured with `performance.now()`. It starts just before creating the training client and submitting the training request and ends after the model has been hydrated and its forwarded worker event stream has drained. It includes the request's lock and queue waits, worker-pool startup, worker data loading, fitting and result transfer. It excludes the train/validation split, building the training rows, scoring, evaluation, the `onModel` hook and cleanup, so it is at most the run's `durationMs`. */
	readonly durationMs: number;
	/** Rows the model was fitted on; equals `trainIndices.length`. */
	readonly sampleCount: number;
	/** Transformer fitted on the training rows only; present when `preprocessing` was requested. */
	readonly preprocessor?: FittedTabularPreprocessor;
	/** Encoded feature names; present with `preprocessor` and equal to the result's. */
	readonly featureNamesOut?: readonly string[];
	/** Source-column mapping aligned with featureNamesOut. */
	readonly outputColumns?: readonly TabularOutputColumn[];
}
/** Result of one holdout. */
export interface HoldoutValidationResult<A extends NestedCVClassifier = NestedCVClassifier> {
	/** Identifier of the target binding and held-out source rows. */
	readonly partitionKey: string;
	readonly trainIndices: Uint32Array;
	readonly validationIndices: Uint32Array;
	readonly diagnostics: ClassificationDiagnostics;
	readonly featureNamesOut?: readonly string[];
	/** Source-column mapping aligned with featureNamesOut. */
	readonly outputColumns?: readonly TabularOutputColumn[];
	readonly evaluation?: ClassifierEvaluationResult;
	/** Present only when the request sets `returnFit: true`; the caller owns its model. */
	readonly fit?: HoldoutValidationFit<A>;
}
/** Observable, cancellable holdout run. */
export interface HoldoutValidationRun<A extends NestedCVClassifier = NestedCVClassifier> {
	readonly result: Promise<HoldoutValidationResult<A>>;
	readonly trainingMetrics: Promise<TrainingMetrics>;
	readonly events: AsyncIterable<HoldoutValidationEvent>;
	cancel(): void;
}
function invalid(message: string): never {
	throw new TrainingError('invalid-request', message);
}
function check(signal: AbortSignal): void {
	if (signal.aborted) throw createAbortError();
}

function splitFromPlan(plan: HoldoutPartitionPlan) {
	const testIndices = plan.validationIndices;
	const trainIndices = new Uint32Array(plan.sampleCount - testIndices.length);
	let train = 0;
	let validation = 0;
	for (let row = 0; row < plan.sampleCount; row++) {
		if (testIndices[validation] === row) validation++;
		else trainIndices[train++] = row;
	}
	return { trainIndices, testIndices };
}
/** Gather raw coded rows by source index into a fresh row-major buffer. @internal */
function gatherCodes(
	features: Float64Array,
	featureCount: number,
	indices: Uint32Array
): Float64Array {
	const codes = new Float64Array(indices.length * featureCount);
	for (let row = 0; row < indices.length; row++)
		codes.set(
			features.subarray(indices[row]! * featureCount, (indices[row]! + 1) * featureCount),
			row * featureCount
		);
	return codes;
}
/** Fit one classifier on a training split and evaluate its held-out rows.
 * Its fit requests the origin lock separately from other training requests.
 * @param request - Classifier, data and split options.
 * @param options - Optional cancellation signal and an awaited `onModel` hook that receives the
 * fitted model once, with `kind: 'holdout'`, after evaluation is collected and before `fold-complete`;
 * the run then disposes the model unless `returnFit` returns it.
 * @returns An observable run with a result and end-to-end duration.
 * @throws {Error} Failures are delivered through the run promises.
 * @example
 * ```ts
 * import { ArrayDatasetProvider, holdoutValidate } from 'web-ml';
 * const data = new ArrayDatasetProvider(4, 1, 1, new Float64Array([0, 1, 2, 3]), new Float64Array([0, 0, 1, 1]));
 * const result = await holdoutValidate({
 *   algorithm: 'decision-tree-classifier',
 *   data,
 *   testRatio: 0.5,
 *   returnFit: true
 * }).result;
 * console.log(result.validationIndices, result.fit?.sampleCount);
 * // SVC fits are native: call result.fit?.model.dispose() when you are finished with them.
 * ```
 */
export function holdoutValidate<A extends NestedCVClassifier = NestedCVClassifier>(
	request: HoldoutValidationRequest<A>,
	options: {
		readonly signal?: AbortSignal;
		/** Awaited page-side hook called once with the held-out fit, before disposal or return. */
		readonly onModel?: FittedModelHook<FittedModelFor<A>>;
	} = {}
): HoldoutValidationRun<A> {
	const controller = new AbortController(),
		stream = new CrossValidationEventStream<HoldoutValidationEvent>();
	const abort = () => controller.abort();
	if (options.signal?.aborted) abort();
	else options.signal?.addEventListener('abort', abort, { once: true });
	const outcome = runHoldout(request, controller.signal, stream, options.onModel)
		.then((value) => {
			if (controller.signal.aborted && value.result.fit)
				disposeHydratedResult(value.result.fit.model);
			check(controller.signal);
			stream.push({ type: 'completed' });
			return value;
		})
		.catch((error: unknown) => {
			if (
				controller.signal.aborted ||
				(error instanceof Error && error.name === 'AbortError')
			) {
				const e =
					error instanceof Error && error.name === 'AbortError'
						? error
						: createAbortError();
				stream.push({ type: 'cancelled' });
				throw e;
			}
			stream.push({
				type: 'failed',
				error: {
					code: error instanceof TrainingError ? error.code : 'numerical-failure',
					message: error instanceof Error ? error.message : String(error)
				}
			});
			throw error;
		})
		.finally(() => {
			options.signal?.removeEventListener('abort', abort);
			stream.close();
		});
	const result = outcome.then((value) => value.result),
		trainingMetrics = outcome.then((value) => value.trainingMetrics);
	trainingMetrics.catch(() => undefined);
	return { result, trainingMetrics, events: stream, cancel: abort };
}
async function runHoldout<A extends NestedCVClassifier>(
	request: HoldoutValidationRequest<A>,
	signal: AbortSignal,
	stream: CrossValidationEventStream<HoldoutValidationEvent>,
	hook: FittedModelHook<FittedModelFor<A>> | undefined
): Promise<{ result: HoldoutValidationResult<A>; trainingMetrics: TrainingMetrics }> {
	const started = performance.now();
	check(signal);
	if (!request || !(HOLDOUT_ALGORITHMS as readonly string[]).includes(request.algorithm))
		invalid('Unsupported holdout classifier.');
	if (
		'folds' in request ||
		'scoring' in request ||
		'refit' in request ||
		'includeMetrics' in request ||
		'maxWorkers' in request ||
		'memoryBudgetBytes' in request
	)
		invalid('Unsupported holdout option.');
	assertFittedModelHook(hook);
	if (request.returnFit !== undefined && typeof request.returnFit !== 'boolean')
		invalid('returnFit must be a boolean.');
	const plan = partitionPlanForRequest(request.partitions, 'holdout', request.randomState);
	if (plan && request.testRatio !== undefined)
		invalid('partitions cannot be combined with testRatio.');
	const { data, preprocessing } = request;
	if (
		!data ||
		!Number.isSafeInteger(data.sampleCount) ||
		data.sampleCount < 1 ||
		!Number.isSafeInteger(data.featureCount) ||
		data.featureCount < 1 ||
		data.targetCount !== 1
	)
		invalid('Invalid data dimensions.');
	if (plan) assertPartitionRows(plan, data.sampleCount);
	if (request.randomState !== undefined && !Number.isFinite(request.randomState))
		invalid('randomState must be finite.');
	assertOriginalClassOptions(request);
	if (preprocessing) assertTabularOptions(preprocessing, data.featureCount);
	const options = request.options ?? {};
	if (
		request.algorithm === 'logistic-regression' &&
		'multiLabel' in options &&
		options.multiLabel !== undefined &&
		options.multiLabel !== false
	)
		invalid('Multi-label classifiers are not supported.');
	const features = allocateEvaluationFloat(data.sampleCount * data.featureCount),
		targets = allocateEvaluationFloat(data.sampleCount);
	if (preprocessing) {
		features.fill(Infinity);
		targets.fill(NaN);
	}
	await data.load(features, targets, signal);
	check(signal);
	if (
		features.some((v) =>
			preprocessing ? v === Infinity || v === -Infinity : !Number.isFinite(v)
		) ||
		targets.some((v) => !Number.isFinite(v))
	)
		invalid('Invalid features or targets.');
	if (targets.some((t) => !Number.isInteger(t) || t < 0 || t >= MAX_DIAGNOSTIC_CLASSES))
		invalid('Classification targets must be non-negative integers.');
	const labelRequest = {
		algorithm: request.algorithm,
		classLabels: request.classLabels,
		targets
	};
	const labels =
		labelRequest.classLabels === undefined
			? evaluationAllocation(() => resolveClassLabels(labelRequest))
			: resolveClassLabels(labelRequest);
	if (
		!labels.length ||
		labels.length > MAX_DIAGNOSTIC_CLASSES ||
		labels.some(
			(label) =>
				!(
					typeof label === 'string' ||
					typeof label === 'boolean' ||
					(typeof label === 'number' && Number.isFinite(label))
				)
		) ||
		targets.some((t) => t >= labels.length)
	)
		invalid('Invalid classLabels or target indices.');
	const evaluation = request.evaluation;
	const positive =
		evaluation !== undefined ? validateClassifierEvaluation(evaluation, labels) : null;
	if (plan) assertPartitionTargets(plan, targets, data.targetCount);
	const { trainIndices, testIndices } = evaluationAllocation(() =>
		plan
			? splitFromPlan(plan)
			: holdoutStep(targets, request.testRatio!, request.randomState ?? 0)
	);
	if (
		request.algorithm === 'logistic-regression' ||
		request.algorithm === 'support-vector-classifier' ||
		request.algorithm === 'decision-tree-classifier'
	)
		assertClassWeight((options as { readonly classWeight?: unknown }).classWeight, labels);
	assertObservedPriors(
		request.algorithm,
		options as Readonly<Record<string, unknown>>,
		labels,
		evaluationAllocation(() => Array.from(trainIndices, (row) => targets[row]!)),
		'holdout training partition'
	);
	const partitionKey =
		plan?.partitionKey ??
		computePartitionKey(
			{
				sampleCount: data.sampleCount,
				targets: { width: data.targetCount, digest: targetDigest(targets) }
			},
			{ kind: 'holdout', validationIndices: testIndices }
		);
	check(signal);
	stream.push({ type: 'fold-start', foldIndex: 0, foldCount: 1 });
	const trainData = indexedTrainingData(
		features,
		targets,
		data.sampleCount,
		data.featureCount,
		1,
		trainIndices,
		evaluationAllocation
	);
	const trainRequest = {
		algorithm: request.algorithm,
		data: trainData,
		options,
		classLabels: labels,
		...(preprocessing ? { preprocessing } : {})
	} as TrainingRequestFor<A>;
	const fitStart = performance.now();
	const run = createTrainingClient().train(trainRequest, { signal });
	const forwarding = (async () => {
		for await (const event of run.events)
			stream.push({ type: 'fold-progress', foldIndex: 0, event });
	})();
	let model: FittedModelFor<A> | undefined;
	let preprocessor: FittedTabularPreprocessor | undefined;
	let fitDurationMs = 0;
	let fitReturned = false;
	try {
		const fit = await run.result;
		model = fit.model as FittedModelFor<A>;
		preprocessor = (fit as { readonly preprocessor?: FittedTabularPreprocessor }).preprocessor;
		await forwarding;
		fitDurationMs = performance.now() - fitStart;
	} catch (error) {
		await forwarding.catch(() => undefined);
		if (model) disposeHydratedResult(model);
		throw error;
	}
	let result: HoldoutValidationResult<A>;
	try {
		check(signal);
		let hookValidation: Float64Array | undefined;
		const rowsFor = async (
			indices: Uint32Array,
			withScores: boolean,
			captureForHook = false
		) => {
			let values = allocateEvaluationFloat(indices.length * data.featureCount);
			for (let row = 0; row < indices.length; row++)
				values.set(
					features.subarray(
						indices[row]! * data.featureCount,
						(indices[row]! + 1) * data.featureCount
					),
					row * data.featureCount
				);
			let width = data.featureCount;
			if (preprocessing && preprocessor) {
				width = preprocessor.featureNamesOut.length;
				const encoded = allocateEvaluationFloat(indices.length * width);
				preprocessor.transformCoded(
					values,
					indices.length,
					preprocessing.columns,
					encoded,
					'holdout',
					evaluationAllocation
				);
				values = encoded;
			}
			if (captureForHook) hookValidation = values.slice();
			const state = await extractEvaluationRows(
				model as FittedModelFor<NestedCVClassifier>,
				values,
				indices.length,
				width,
				positive,
				signal,
				false,
				labels.length === 2,
				withScores
			);
			const block = makeEvaluationBlock({
				sourceRowIndex: indices,
				partitionIndex: 0,
				truth: evaluationAllocation(() =>
					Array.from(indices, (row) => labels[targets[row]!]!)
				),
				predictions: state.predictions as ClassificationLabel[],
				fittedLabels: state.classes,
				classLabels: labels,
				positiveLabel: positive,
				probabilities: state.probabilities,
				probabilitySource: state.probabilitySource,
				decisionScores: state.decisionScores,
				decisionPositiveLabel: state.positiveLabel,
				signal
			});
			return block;
		};
		const block = await rowsFor(
			testIndices,
			!!(evaluation?.outputs || evaluation?.reports),
			!!hook && !!preprocessing
		);
		const diagnostics = evaluationAllocation(() =>
			classificationDiagnosticsFromIndices(block.trueIndex, block.predictedIndex, labels)
		);
		const trainingReports: ClassificationPartitionReport[] = [];
		if (evaluation?.trainingReports)
			trainingReports.push(
				classificationPartitionReport(await rowsFor(trainIndices, true), labels, positive)
			);
		const baselines = (evaluation?.baselines ?? []).map((strategy) => {
			check(signal);
			return {
				strategy,
				blocks: [
					baselineEvaluationBlock(
						strategy,
						0,
						evaluationAllocation(() =>
							Uint32Array.from(trainIndices, (row, i) => {
								if (i % 4096 === 0) check(signal);
								return targets[row]!;
							})
						),
						evaluationAllocation(() =>
							Uint32Array.from(testIndices, (row, i) => {
								if (i % 4096 === 0) check(signal);
								return targets[row]!;
							})
						),
						testIndices,
						labels,
						positive,
						request.randomState,
						signal
					)
				]
			};
		});
		check(signal);
		if (hook) {
			let hookPreprocessing: FittedModelPreprocessingContext | undefined;
			if (preprocessing && preprocessor)
				hookPreprocessing = buildHookPreprocessing(
					preprocessor,
					preprocessing.columns,
					gatherCodes(features, data.featureCount, trainIndices),
					trainIndices.length,
					hookValidation,
					'holdout'
				);
			await invokeFittedModelHook(
				hook,
				model as FittedModelFor<A>,
				{
					kind: 'holdout',
					trainingIndices: trainIndices.slice(),
					validationIndices: testIndices.slice(),
					...(hookPreprocessing ? { preprocessing: hookPreprocessing } : {})
				},
				signal
			);
		}
		stream.push({
			type: 'fold-complete',
			foldIndex: 0,
			score: diagnostics.accuracy,
			meanScore: diagnostics.accuracy
		});
		result = {
			partitionKey,
			trainIndices,
			validationIndices: testIndices,
			diagnostics,
			...(preprocessor
				? {
						featureNamesOut: preprocessor.featureNamesOut,
						outputColumns: preprocessor.outputColumns
					}
				: {}),
			...(evaluation
				? {
						evaluation: buildClassifierEvaluationResult(
							evaluation,
							labels,
							[block],
							trainingReports,
							baselines,
							signal
						)
					}
				: {}),
			...(request.returnFit === true
				? {
						fit: {
							model: model as FittedModelFor<A>,
							durationMs: fitDurationMs,
							sampleCount: trainIndices.length,
							...(preprocessor
								? {
										preprocessor,
										featureNamesOut: preprocessor.featureNamesOut,
										outputColumns: preprocessor.outputColumns
									}
								: {})
						}
					}
				: {})
		};
		// Ownership passes to the caller only once the complete result exists.
		fitReturned = result.fit !== undefined;
	} finally {
		if (model && !fitReturned) disposeHydratedResult(model);
	}
	try {
		check(signal);
	} catch (error) {
		if (model && fitReturned) disposeHydratedResult(model);
		throw error;
	}
	return { result, trainingMetrics: { durationMs: performance.now() - started } };
}
