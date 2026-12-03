import { TrainingError, createAbortError } from './errors';
/** @internal */
export { validateMultiLabelAssignments } from './fold-assignments';
import { canonicalScoring, SCORER_DEFINITIONS } from '../metrics/scorers';
import {
	hyperbandBrackets,
	hyperbandEta as eta,
	plannedTuningEvaluations,
	resolveTuningMultiLabel
} from './tuning-schedule';
/** @internal */
export {
	MULTINOMIAL_MULTI_LABEL_MESSAGE,
	hyperbandBrackets,
	plannedTuningEvaluations,
	resolveTuningMultiLabel
} from './tuning-schedule';
import type { ThresholdTuningScoring } from './types';
import { evaluateClassification } from '../metrics/classification-report';
import { evaluateRegression } from '../metrics/regression-report';
import type { ClassificationLabel } from '../types';
import type { ProbabilitySource } from '../metrics/types';
import { WeightCache, type TuningCheckpoint } from './WeightCache';
import {
	binaryThresholdScore,
	selectBinaryDecisionThreshold,
	type BinaryThresholdSamples
} from '../core/classification-threshold';
import type {
	FittedTrainingResult,
	HyperparameterTuningTrainingRequest,
	TuningTrialSummary
} from './types';

export interface TuningEvaluation {
	readonly result: FittedTrainingResult;
	readonly optimizerState?: Readonly<Record<string, unknown>>;
	readonly score: number;
	readonly metrics?:
		| import('../metrics/types').ClassificationMetrics
		| import('../metrics/types').RegressionMetrics;
	/** Why the requested single-partition report could not be built, when the score completed. */
	readonly metricsError?: string;
	readonly pooled?: TrialRows;
	/** Raw validation outputs used to choose one pooled threshold across inner folds. */
	readonly thresholdSamples?: BinaryThresholdSamples;
}

type TrialRows =
	| {
			readonly task: 'multi-label';
			readonly classes: readonly ClassificationLabel[];
			readonly truth: Uint8Array;
			readonly predicted: Uint8Array;
			readonly probabilities?: Float64Array;
	  }
	| {
			readonly task: 'classification';
			readonly classes: readonly ClassificationLabel[];
			readonly truth: readonly ClassificationLabel[];
			readonly predicted: readonly ClassificationLabel[];
			readonly probabilities?: Float64Array;
			readonly decisionScores?: Float64Array;
			readonly probabilitySource?: ProbabilitySource;
			readonly unseenTruth: boolean;
	  }
	| {
			readonly task: 'regression';
			readonly truth: Float64Array;
			readonly predicted: Float64Array;
			readonly outputCount: number;
			readonly adjustedR2FeatureCount?: number;
	  };

export interface TuningExecutionContext {
	readonly runId: number;
	readonly request: HyperparameterTuningTrainingRequest;
	readonly signal?: AbortSignal;
	readonly cache: WeightCache;
	readonly evaluate: (
		trialId: number,
		params: Readonly<Record<string, unknown>>,
		resource: number | undefined,
		resume: TuningCheckpoint | undefined,
		foldIndex?: number,
		recordDuration?: (durationMs: number) => void
	) => Promise<TuningEvaluation>;
	/** Fit the selected parameters on the full inner-CV dataset after scoring. */
	readonly finalize?: (
		params: Readonly<Record<string, unknown>>
	) => Promise<FittedTrainingResult>;
	/** Release all compute workers after one Random Search batch or Hyperband rung. */
	readonly releaseRung: (resource?: number) => Promise<void>;
	readonly progress: (event: {
		readonly trialsCompleted: number;
		readonly totalTrials: number;
		readonly activeTrials: number;
		readonly rung: number;
		readonly bestScore?: number;
	}) => void;
	readonly concurrency: number;
}

/** Build one report from rows scattered back to their original fold positions. @internal */
function buildPooledTrialReport(
	request: HyperparameterTuningTrainingRequest,
	folds: readonly TrialRows[],
	threshold?: number
): NonNullable<TuningEvaluation['metrics']> {
	const assignments =
		request.innerFoldAssignments ?? new Uint32Array(request.validationSampleCount);
	const first = folds[0]!;
	const indices = Array.from({ length: folds.length }, () => [] as number[]);
	for (let row = 0; row < assignments.length; row++) {
		const fold = indices[assignments[row]!];
		if (!fold) throw new TrainingError('numerical-failure', 'Invalid pooled fold assignment.');
		fold.push(row);
	}
	if (first.task === 'regression') {
		const truth = new Float64Array(assignments.length * first.outputCount),
			predicted = new Float64Array(truth.length);
		for (let f = 0; f < folds.length; f++) {
			const fold = folds[f]!;
			if (
				fold.task !== 'regression' ||
				fold.outputCount !== first.outputCount ||
				fold.truth.length !== indices[f]!.length * first.outputCount
			)
				throw new TrainingError('numerical-failure', 'Invalid pooled regression rows.');
			indices[f]!.forEach((row, i) => {
				for (let c = 0; c < first.outputCount; c++) {
					truth[row * first.outputCount + c] = fold.truth[i * first.outputCount + c]!;
					predicted[row * first.outputCount + c] =
						fold.predicted[i * first.outputCount + c]!;
				}
			});
		}
		const adjustedR2FeatureCount =
			first.adjustedR2FeatureCount !== undefined &&
			folds.every(
				(f) =>
					f.task === 'regression' &&
					f.adjustedR2FeatureCount === first.adjustedR2FeatureCount
			)
				? first.adjustedR2FeatureCount
				: undefined;
		return evaluateRegression({
			yTrue: truth,
			yPred: predicted,
			sampleCount: assignments.length,
			outputCount: first.outputCount,
			adjustedR2FeatureCount,
			completeMetrics: request.trialMetrics?.completeMetrics
		});
	}
	if (first.task === 'multi-label') {
		const k = first.classes.length,
			truth = new Uint8Array(assignments.length * k),
			predicted = new Uint8Array(truth.length);
		const probabilities = folds.every(
			(fold) => fold.task === 'multi-label' && fold.probabilities
		)
			? new Float64Array(truth.length)
			: undefined;
		for (let f = 0; f < folds.length; f++) {
			const fold = folds[f]!;
			if (
				fold.task !== 'multi-label' ||
				fold.classes.length !== k ||
				fold.classes.some((label, c) => label !== first.classes[c]) ||
				fold.truth.length !== indices[f]!.length * k ||
				fold.predicted.length !== fold.truth.length
			)
				throw new TrainingError('numerical-failure', 'Invalid pooled multi-label rows.');
			indices[f]!.forEach((row, i) => {
				truth.set(fold.truth.subarray(i * k, (i + 1) * k), row * k);
				predicted.set(fold.predicted.subarray(i * k, (i + 1) * k), row * k);
				if (probabilities && fold.probabilities)
					probabilities.set(fold.probabilities.subarray(i * k, (i + 1) * k), row * k);
			});
		}
		return evaluateClassification({
			task: 'multi-label',
			classes: first.classes,
			yTrue: truth,
			yPred: predicted,
			probabilities,
			completeMetrics: request.trialMetrics?.completeMetrics
		});
	}
	const labels = first.classes,
		k = labels.length;
	const truth = Array<ClassificationLabel>(assignments.length),
		predicted = Array<ClassificationLabel>(assignments.length);
	const probabilities = folds.every((f) => f.task === 'classification' && f.probabilities)
		? new Float64Array(assignments.length * k)
		: undefined;
	const scores =
		k === 2 && folds.every((f) => f.task === 'classification' && f.decisionScores)
			? new Float64Array(assignments.length)
			: undefined;
	let unseen = false;
	for (let f = 0; f < folds.length; f++) {
		const fold = folds[f]!;
		if (
			fold.task !== 'classification' ||
			fold.truth.length !== indices[f]!.length ||
			fold.classes.length !== k ||
			fold.classes.some((label, c) => label !== labels[c])
		)
			throw new TrainingError('numerical-failure', 'Invalid pooled classification rows.');
		unseen ||= fold.unseenTruth;
		indices[f]!.forEach((row, i) => {
			truth[row] = fold.truth[i]!;
			predicted[row] = fold.predicted[i]!;
			if (probabilities && fold.probabilities)
				probabilities.set(fold.probabilities.subarray(i * k, (i + 1) * k), row * k);
			if (scores && fold.decisionScores) scores[row] = fold.decisionScores[i]!;
		});
	}
	const positiveLabel =
		k === 2 ? (request.thresholdTuning?.positiveLabel ?? labels[1]) : undefined;
	if (threshold !== undefined && probabilities && positiveLabel !== undefined) {
		const pos = labels.indexOf(positiveLabel),
			negative = labels[1 - pos]!;
		for (let row = 0; row < assignments.length; row++)
			predicted[row] = probabilities[row * k + pos]! >= threshold ? positiveLabel : negative;
	}
	const report = evaluateClassification({
		task: 'single-label',
		classes: labels,
		yTrue: truth,
		yPred: predicted,
		probabilities,
		probabilitySource: probabilities ? first.probabilitySource : undefined,
		binaryDecisionScores: scores,
		positiveLabel,
		completeMetrics: request.trialMetrics?.completeMetrics
	});
	if (!unseen || report.task === 'multi-label') return report;
	const unavailable = { available: false, reason: 'unseen-validation-labels' } as const;
	return {
		...report,
		logLoss: unavailable,
		brierScore: unavailable,
		...(request.trialMetrics?.completeMetrics
			? {
					rocAuc: unavailable,
					averagePrecision: unavailable,
					...(report.task === 'multiclass'
						? { rocAucPerClass: unavailable, averagePrecisionPerClass: unavailable }
						: {})
				}
			: {})
	};
}

interface TrialWork {
	readonly trialId: number;
	readonly params: Readonly<Record<string, unknown>>;
	readonly resource?: number;
	readonly rung: number;
	readonly resumeRung?: number;
}

const CHAMPION_ID = 0;
const CHAMPION_RUNG = -1;
const MAX_RANDOM_SEARCH_TRIALS = 100_000;

/**
 * Run Random Search or full Hyperband while caching only portable model checkpoints.
 *
 * @param context - Search request, worker-backed evaluator, cancellation, and progress hooks.
 * @returns Best portable model result and compact trial summaries.
 * @throws {TrainingError} If search configuration, storage, or every candidate fails.
 * @example
 * ```ts
 * const result = await executeTuningSearch(context);
 * ```
 * @internal
 */
export async function executeTuningSearch(context: TuningExecutionContext): Promise<{
	readonly bestParams: Readonly<Record<string, unknown>>;
	readonly bestScore: number;
	readonly bestDecisionThreshold?: number;
	readonly decisionThresholdPositiveLabel?: import('../metrics').ClassificationLabel;
	readonly bestResult: FittedTrainingResult;
	readonly bestTrialId: number;
	readonly trials: readonly TuningTrialSummary[];
}> {
	const { request, cache } = context;
	validateTuningRequest(request);
	try {
		await cache.removeStaleEntries();
	} catch (error) {
		cache.close();
		throw error;
	}
	const randomState = request.strategy.randomState ?? 0;
	const random = createRandom(randomState);
	const summaries: TuningTrialSummary[] = [];
	let trialsCompleted = 0;
	let activeTrials = 0;
	const totalTrials = plannedTuningEvaluations(request.strategy);
	let bestScore =
		SCORER_DEFINITIONS[request.scoring].direction === 'max'
			? Number.NEGATIVE_INFINITY
			: Number.POSITIVE_INFINITY;
	let bestParams: Readonly<Record<string, unknown>> | undefined;
	let bestTrialId = -1;
	let bestDecisionThreshold: number | undefined;

	const report = (rung: number): void => {
		context.progress({
			trialsCompleted,
			totalTrials,
			activeTrials,
			rung: Math.max(0, rung),
			bestScore: Number.isFinite(bestScore) ? bestScore : undefined
		});
	};

	const evaluateAndCache = async (work: TrialWork): Promise<TuningTrialSummary> => {
		throwIfAborted(context.signal);
		activeTrials += 1;
		report(work.rung);
		let durationTotal = 0;
		try {
			const foldCount = request.innerFoldCount ?? 1;
			let scoreTotal = 0;
			let representativeResult: FittedTrainingResult | undefined;
			let metrics: TuningEvaluation['metrics'];
			let metricsError: string | undefined;
			const foldScores = new Float64Array(foldCount);
			const pooled: TrialRows[] = [];
			const thresholdSamples: BinaryThresholdSamples[] = [];
			for (let foldIndex = 0; foldIndex < foldCount; foldIndex += 1) {
				throwIfAborted(context.signal);
				const resume =
					work.resumeRung === undefined
						? undefined
						: await cache.get(context.runId, work.trialId, work.resumeRung, foldIndex);
				if (work.resumeRung !== undefined && !resume)
					throw new TrainingError(
						'storage-unavailable',
						`A promoted Hyperband checkpoint is missing for inner fold ${foldIndex}.`
					);
				const evaluation = await context.evaluate(
					work.trialId,
					work.params,
					work.resource,
					resume,
					request.innerFoldCount === undefined ? undefined : foldIndex,
					(durationMs: number) => {
						durationTotal += durationMs;
					}
				);
				throwIfAborted(context.signal);
				if (!request.thresholdTuning && !Number.isFinite(evaluation.score))
					throw new TrainingError(
						'numerical-failure',
						`A tuning trial produced a non-finite score on inner fold ${foldIndex}.`
					);
				if (work.rung >= 0)
					await cache.put(
						context.runId,
						work.trialId,
						work.rung,
						evaluation.result,
						foldIndex,
						evaluation.optimizerState
					);
				if (request.thresholdTuning) {
					if (!evaluation.thresholdSamples)
						throw new TrainingError(
							'numerical-failure',
							'Threshold tuning requires validation probabilities from every fold.'
						);
					thresholdSamples.push(evaluation.thresholdSamples);
				} else {
					scoreTotal += evaluation.score;
					foldScores[foldIndex] = evaluation.score;
				}
				if (foldIndex === 0) representativeResult = evaluation.result;
				if (foldCount === 1) {
					metrics = evaluation.metrics;
					metricsError = evaluation.metricsError;
				}
				if (request.trialMetrics && (foldCount > 1 || request.thresholdTuning)) {
					if (!evaluation.pooled)
						throw new TrainingError('numerical-failure', 'Missing pooled trial rows.');
					pooled.push(evaluation.pooled);
				}
			}
			const selectedThreshold = request.thresholdTuning
				? selectBinaryDecisionThreshold(
						mergeThresholdSamples(thresholdSamples),
						canonicalScoring(request.scoring) as ThresholdTuningScoring
					)
				: undefined;
			const evaluationScore = selectedThreshold?.score ?? scoreTotal / foldCount;
			if (selectedThreshold)
				thresholdSamples.forEach((samples, index) => {
					foldScores[index] = scoreThresholdSamples(
						samples,
						canonicalScoring(request.scoring) as ThresholdTuningScoring,
						selectedThreshold.threshold
					);
				});
			if (pooled.length) {
				const captured = captureTrialReport(() =>
					buildPooledTrialReport(request, pooled, selectedThreshold?.threshold)
				);
				metrics = captured.report;
				metricsError = captured.error;
			}
			const eligibleChampion =
				request.strategy.kind === 'random-search' ||
				work.resource === request.strategy.maxResource;
			if (
				eligibleChampion &&
				(isBetter(request.scoring, evaluationScore, bestScore) ||
					(evaluationScore === bestScore &&
						(bestTrialId < 0 || work.trialId < bestTrialId)))
			) {
				bestScore = evaluationScore;
				bestParams = championParameters(request, work.params, work.resource);
				bestTrialId = work.trialId;
				bestDecisionThreshold = selectedThreshold?.threshold;
				if (context.finalize === undefined)
					await cache.put(
						context.runId,
						CHAMPION_ID,
						CHAMPION_RUNG,
						representativeResult!
					);
			}
			trialsCompleted += 1;
			const summary: TuningTrialSummary = {
				trialId: work.trialId,
				params: work.params,
				score: evaluationScore,
				foldScores,
				status: 'completed',
				...(metrics ? { metrics } : {}),
				...(metricsError === undefined ? {} : { metricsError }),
				resource: work.resource,
				durationMs: durationTotal
			};
			summaries.push(summary);
			return summary;
		} catch (error) {
			if (isFatal(error) || isAbort(error)) throw error;
			trialsCompleted += 1;
			const summary: TuningTrialSummary = {
				trialId: work.trialId,
				params: work.params,
				status: 'failed',
				resource: work.resource,
				error: error instanceof Error ? error.message : String(error),
				durationMs: durationTotal
			};
			summaries.push(summary);
			return summary;
		} finally {
			activeTrials -= 1;
			report(work.rung);
		}
	};

	try {
		if (request.strategy.kind === 'random-search') {
			let nextTrialId = 1;
			while (nextTrialId <= request.strategy.nTrials) {
				const count = Math.min(
					context.concurrency,
					request.strategy.nTrials - nextTrialId + 1
				);
				const works = Array.from({ length: count }, () => ({
					trialId: nextTrialId++,
					params: candidateParameters(request, random),
					rung: -2
				}));
				await mapConcurrent(works, context.concurrency, evaluateAndCache);
			}
			await context.releaseRung();
		} else {
			let nextTrialId = 1;
			const strategy = request.strategy;
			for (const bracket of hyperbandBrackets(strategy)) {
				throwIfAborted(context.signal);
				let survivors = Array.from({ length: bracket.initialTrials }, () => ({
					trialId: nextTrialId++,
					params: candidateParameters(request, random)
				}));
				for (let rung = 0; rung < bracket.budgets.length; rung += 1) {
					throwIfAborted(context.signal);
					const resource = bracket.budgets[rung]!;
					const previousRung = rung - 1;
					const rungResults = await mapConcurrent(
						survivors.map((trial) => ({
							...trial,
							resource,
							rung,
							resumeRung: previousRung >= 0 ? previousRung : undefined
						})),
						context.concurrency,
						evaluateAndCache
					);
					await context.releaseRung(resource);
					const completed = rungResults
						.filter((summary) => summary.status === 'completed')
						.sort((left, right) => compareTrials(request.scoring, left, right));
					const keepCount =
						rung === bracket.budgets.length - 1
							? completed.length
							: Math.max(1, Math.ceil(survivors.length / eta(strategy)));
					const promoted = completed.slice(0, keepCount);
					const promotedIds = new Set(promoted.map((trial) => trial.trialId));
					for (const trial of survivors) {
						if (!promotedIds.has(trial.trialId)) {
							for (
								let foldIndex = 0;
								foldIndex < (request.innerFoldCount ?? 1);
								foldIndex += 1
							)
								await cache.delete(context.runId, trial.trialId, rung, foldIndex);
							const summaryIndex = summaries.findIndex(
								(summary) =>
									summary.trialId === trial.trialId &&
									summary.resource === resource
							);
							if (summaryIndex >= 0)
								summaries[summaryIndex] = {
									...summaries[summaryIndex]!,
									status: 'pruned'
								};
						}
					}
					if (previousRung >= 0)
						for (const trial of survivors)
							for (
								let foldIndex = 0;
								foldIndex < (request.innerFoldCount ?? 1);
								foldIndex += 1
							)
								await cache.delete(
									context.runId,
									trial.trialId,
									previousRung,
									foldIndex
								);
					survivors = promoted.map(({ trialId, params }) => ({
						trialId,
						params
					}));
					if (rung < bracket.budgets.length - 1 && (strategy.cooldownMs ?? 100) > 0)
						await delay(strategy.cooldownMs ?? 100, context.signal);
				}
			}
		}

		if (!bestParams || bestTrialId < 0)
			throw new TrainingError(
				'numerical-failure',
				'Every hyperparameter tuning trial failed.'
			);
		const bestCheckpoint = context.finalize
			? undefined
			: await cache.get(context.runId, CHAMPION_ID, CHAMPION_RUNG);
		const bestResult = context.finalize
			? await context.finalize(bestParams)
			: bestCheckpoint?.result;
		if (!bestResult)
			throw new TrainingError(
				'storage-unavailable',
				'The best tuning checkpoint is missing.'
			);
		return {
			bestParams,
			bestScore,
			bestDecisionThreshold,
			decisionThresholdPositiveLabel: request.thresholdTuning
				? thresholdPositiveLabel(request)
				: undefined,
			bestResult,
			bestTrialId,
			trials: summaries.sort(
				(left, right) =>
					left.trialId - right.trialId || (left.resource ?? 0) - (right.resource ?? 0)
			)
		};
	} finally {
		try {
			await context.releaseRung();
		} finally {
			await cache.clearRun(context.runId);
		}
	}
}

/**
 * Sample every parameter domain with a seeded pseudo-random generator.
 *
 * @param space - Search domains keyed by estimator option.
 * @param random - Seeded random source returning values in `[0, 1)`.
 * @returns One candidate parameter object.
 * @throws {TrainingError} If any domain is malformed or empty.
 * @example
 * ```ts
 * const options = sampleSearchSpace({ alpha: { kind: 'log-uniform', min: 0.01, max: 10 } }, Math.random);
 * ```
 * @internal
 */
export function sampleSearchSpace(
	space: Readonly<Record<string, unknown>>,
	random: () => number
): Readonly<Record<string, unknown>> {
	const sample: Record<string, unknown> = {};
	for (const [key, rawDomain] of Object.entries(space)) {
		if (!rawDomain || typeof rawDomain !== 'object')
			throw new TrainingError(
				'invalid-request',
				`Search domain for ${key} must be an object.`
			);
		const domain = rawDomain as Record<string, unknown>;
		if (domain.kind === 'categorical') {
			if (!Array.isArray(domain.values) || domain.values.length === 0)
				throw new TrainingError(
					'invalid-request',
					`Categorical domain ${key} must not be empty.`
				);
			sample[key] = structuredClone(
				domain.values[Math.floor(randomUnit(random, key) * domain.values.length)]
			);
			continue;
		}
		const minimum = domain.min;
		const maximum = domain.max;
		if (
			typeof minimum !== 'number' ||
			typeof maximum !== 'number' ||
			!Number.isFinite(minimum) ||
			!Number.isFinite(maximum) ||
			minimum > maximum
		)
			throw new TrainingError('invalid-request', `Numeric domain ${key} has invalid bounds.`);
		if (domain.kind === 'integer') {
			if (
				!Number.isSafeInteger(minimum) ||
				!Number.isSafeInteger(maximum) ||
				!Number.isSafeInteger(maximum - minimum + 1)
			)
				throw new TrainingError(
					'invalid-request',
					`Integer domain ${key} must have integer bounds.`
				);
			sample[key] = Math.floor(randomUnit(random, key) * (maximum - minimum + 1)) + minimum;
		} else if (domain.kind === 'uniform') {
			sample[key] = minimum + randomUnit(random, key) * (maximum - minimum);
		} else if (domain.kind === 'log-uniform') {
			if (minimum <= 0)
				throw new TrainingError(
					'invalid-request',
					`Log-uniform domain ${key} must be positive.`
				);
			sample[key] = Math.exp(
				Math.log(minimum) +
					randomUnit(random, key) * (Math.log(maximum) - Math.log(minimum))
			);
		} else {
			throw new TrainingError('invalid-request', `Unknown search domain kind for ${key}.`);
		}
	}
	return sample;
}

/** Concatenate validation predictions so fold-aware searches select one cutoff.
 * @param parts - Per-inner-fold probability and target arrays.
 * @returns One combined sample collection in fold order.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const pooled = mergeThresholdSamples([foldSamples]);
 * ```
 * @internal
 */
function mergeThresholdSamples(parts: readonly BinaryThresholdSamples[]): BinaryThresholdSamples {
	const length = parts.reduce((total, part) => total + part.probabilities.length, 0);
	const probabilities = new Float64Array(length);
	const positiveTargets = new Uint8Array(length);
	let offset = 0;
	for (const part of parts) {
		probabilities.set(part.probabilities, offset);
		positiveTargets.set(part.positiveTargets, offset);
		offset += part.probabilities.length;
	}
	return { probabilities, positiveTargets };
}

/** Resolve the positive label for a binary search result.
 * @param request - Tuning request containing labels and threshold options.
 * @returns The explicitly selected label or second configured class.
 * @throws {TrainingError} If two class labels cannot be resolved.
 * @example
 * ```ts
 * const positive = thresholdPositiveLabel(request);
 * ```
 * @internal
 */
function thresholdPositiveLabel(
	request: HyperparameterTuningTrainingRequest
): import('../metrics').ClassificationLabel {
	const configured =
		request.classLabels ??
		(request.targetAlgorithm === 'pca-pipeline'
			? (
					request.pipelineEstimator as
						| {
								readonly classLabels?: readonly import('../metrics').ClassificationLabel[];
						  }
						| undefined
				)?.classLabels
			: undefined) ??
		(request.targetAlgorithm === 'logistic-regression' ? [0, 1] : undefined);
	const positiveLabel = request.thresholdTuning?.positiveLabel ?? configured?.[1];
	if (positiveLabel === undefined)
		throw new TrainingError('invalid-request', 'Threshold tuning requires two class labels.');
	return positiveLabel;
}

/** Read and validate one random value before using it to select a domain value.
 * @param random - Seeded source expected to return a value in `[0, 1)`.
 * @param key - Search option being sampled.
 * @returns A validated random fraction.
 * @throws {TrainingError} If the source returns a non-finite or out-of-range value.
 * @example
 * ```ts
 * const value = randomUnit(Math.random, 'alpha');
 * ```
 * @internal
 */
function randomUnit(random: () => number, key: string): number {
	const value = random();
	if (!Number.isFinite(value) || value < 0 || value >= 1)
		throw new TrainingError(
			'invalid-request',
			`Random source for ${key} must return a value in [0, 1).`
		);
	return value;
}

/** Validate strategy support, metric compatibility, and resumable option constraints.
 * @param request - Tuning request received by the orchestrator.
 * @returns Nothing when the request is valid.
 * @throws {TrainingError} If the strategy, algorithm, scorer, or budget domains conflict.
 * @example
 * ```ts
 * validateTuningRequest(request);
 * ```
 * @internal
 */
export function validateTuningRequest(request: HyperparameterTuningTrainingRequest): void {
	if (!request || typeof request !== 'object')
		throw new TrainingError('invalid-request', 'A tuning request object is required.');
	if (!request.strategy || typeof request.strategy !== 'object')
		throw new TrainingError('invalid-request', 'A tuning strategy is required.');
	if (
		!request.searchSpace ||
		typeof request.searchSpace !== 'object' ||
		Array.isArray(request.searchSpace)
	)
		throw new TrainingError('invalid-request', 'searchSpace must be an object.');
	if (!isSupportedAlgorithm(request.targetAlgorithm))
		throw new TrainingError(
			'unsupported-algorithm',
			'The requested tuning algorithm is unsupported.'
		);
	if (request.targetAlgorithm === 'pca-pipeline') {
		if (!request.pipelineEstimator)
			throw new TrainingError(
				'invalid-request',
				'pipelineEstimator is required when tuning a PCA pipeline.'
			);
		if (
			(request.pipelineEstimator as { readonly algorithm: string }).algorithm ===
			'multinomial-nb'
		)
			throw new TrainingError(
				'unsupported-algorithm',
				'PCA pipelines do not support MultinomialNB because PCA scores can be negative.'
			);
		if (request.strategy.kind === 'hyperband')
			throw new TrainingError(
				'unsupported-algorithm',
				'Hyperband is not supported for PCA pipelines; use Random Search.'
			);
		for (const key of Object.keys(request.searchSpace))
			if (!key.startsWith('pca.') && !key.startsWith('estimator.'))
				throw new TrainingError(
					'invalid-request',
					`PCA pipeline search key ${key} must start with pca. or estimator.`
				);
	}
	const multiLabel = resolveTuningMultiLabel(request);
	const hasInnerAssignments = request.innerFoldAssignments !== undefined;
	if (hasInnerAssignments !== (request.innerFoldCount !== undefined))
		throw new TrainingError(
			'invalid-request',
			'innerFoldAssignments and innerFoldCount must be provided together.'
		);
	if (hasInnerAssignments) {
		if (
			!(request.innerFoldAssignments instanceof Uint32Array) ||
			!Number.isSafeInteger(request.innerFoldCount) ||
			request.innerFoldCount! < 2 ||
			request.innerFoldCount! > request.trainingSampleCount
		)
			throw new TrainingError(
				'invalid-request',
				'Inner cross-validation requires a Uint32Array assignment and at least two valid folds.'
			);
		if (request.targetAlgorithm === 'k-means' || request.targetAlgorithm === 'pca')
			throw new TrainingError(
				'unsupported-algorithm',
				'Inner cross-validation supports supervised estimators only.'
			);
		const foldCount = request.innerFoldCount!;
		const assignments = request.innerFoldAssignments!;
		const foldSizes = new Uint32Array(foldCount);
		for (const fold of assignments) {
			if (fold >= foldCount)
				throw new TrainingError(
					'invalid-request',
					'An inner fold assignment is outside the configured fold range.'
				);
			foldSizes[fold] = foldSizes[fold]! + 1;
		}
		if (foldSizes.some((size) => size === 0))
			throw new TrainingError(
				'invalid-request',
				'Every inner fold must contain at least one row.'
			);
	}
	validateSolverSearchCompatibility(request);
	if (
		request.strategy.randomState !== undefined &&
		!Number.isFinite(request.strategy.randomState)
	)
		throw new TrainingError('invalid-request', 'randomState must be finite.');
	if (request.strategy.kind === 'random-search') {
		if (
			!Number.isSafeInteger(request.strategy.nTrials) ||
			request.strategy.nTrials < 1 ||
			request.strategy.nTrials > MAX_RANDOM_SEARCH_TRIALS
		)
			throw new TrainingError(
				'invalid-request',
				`nTrials must be an integer from 1 to ${MAX_RANDOM_SEARCH_TRIALS}.`
			);
	} else if (request.strategy.kind === 'hyperband') {
		const strategy = request.strategy;
		hyperbandBrackets(strategy);
		const scheduledEvaluations = plannedTuningEvaluations(strategy);
		if (scheduledEvaluations > MAX_RANDOM_SEARCH_TRIALS)
			throw new TrainingError(
				'invalid-request',
				`Hyperband schedule exceeds ${MAX_RANDOM_SEARCH_TRIALS} trial evaluations.`
			);
		if (
			request.targetAlgorithm !== 'linear-regression' &&
			request.targetAlgorithm !== 'polynomial-regression' &&
			request.targetAlgorithm !== 'logistic-regression' &&
			request.targetAlgorithm !== 'mlp-classifier' &&
			request.targetAlgorithm !== 'mlp-regressor'
		)
			throw new TrainingError(
				'unsupported-algorithm',
				`Hyperband cannot resume ${request.targetAlgorithm}; use Random Search.`
			);
		if (
			'maxIter' in request.searchSpace ||
			'maxIterations' in request.searchSpace ||
			'nIterations' in request.searchSpace
		)
			throw new TrainingError(
				'invalid-request',
				'Hyperband controls iteration count; remove maxIter, maxIterations, or nIterations from searchSpace.'
			);
		const baseOptions = request.baseOptions as
			{ readonly solver?: unknown; readonly penalty?: unknown } | undefined;
		const searchFields = request.searchSpace as Readonly<Record<string, unknown>>;
		if (
			(request.targetAlgorithm === 'linear-regression' ||
				request.targetAlgorithm === 'polynomial-regression') &&
			baseOptions?.solver !== undefined &&
			baseOptions.solver !== 'sgd' &&
			baseOptions.solver !== 'adam'
		)
			throw new TrainingError(
				'invalid-request',
				'Hyperband LinearRegression and PolynomialRegression require an iterative solver.'
			);
		if (
			(request.targetAlgorithm === 'linear-regression' ||
				request.targetAlgorithm === 'polynomial-regression') &&
			searchFields.solver !== undefined &&
			((searchFields.solver as { readonly kind?: string }).kind !== 'categorical' ||
				!(
					(searchFields.solver as { readonly values?: readonly unknown[] }).values ?? []
				).every((value) => value === 'sgd' || value === 'adam'))
		)
			throw new TrainingError(
				'invalid-request',
				'Hyperband LinearRegression and PolynomialRegression require solver values sgd or adam.'
			);
	} else {
		throw new TrainingError('invalid-request', 'Unknown tuning strategy.');
	}
	if (Object.keys(request.searchSpace).length === 0)
		throw new TrainingError('invalid-request', 'searchSpace must contain at least one option.');
	if (request.scoring === 'validation-inertia' && request.targetAlgorithm !== 'k-means')
		throw new TrainingError('invalid-request', 'validation-inertia is only valid for k-means.');
	if (request.scoring === 'reconstruction-error' && request.targetAlgorithm !== 'pca')
		throw new TrainingError('invalid-request', 'reconstruction-error is only valid for PCA.');
	const metricAlgorithm =
		request.targetAlgorithm === 'pca-pipeline'
			? request.pipelineEstimator!.algorithm
			: request.targetAlgorithm;
	const classifier = isClassifier(metricAlgorithm);
	if (!Object.hasOwn(SCORER_DEFINITIONS, request.scoring))
		throw new TrainingError('invalid-request', 'Unknown tuning scoring metric.');
	const definition = SCORER_DEFINITIONS[request.scoring];
	if ((definition.task === 'classification' || definition.task === 'binary') && !classifier)
		throw new TrainingError('invalid-request', `${request.scoring} requires a classifier.`);
	if (definition.task === 'regression' && !isRegressor(metricAlgorithm))
		throw new TrainingError('invalid-request', `${request.scoring} requires a regressor.`);
	if (multiLabel && request.scoring === 'balanced-accuracy')
		throw new TrainingError(
			'invalid-request',
			"'balanced-accuracy' is defined for single-label classification; use 'recall-macro' for the per-label macro recall."
		);
	if (multiLabel && (definition.task === 'binary' || request.thresholdTuning !== undefined))
		throw new TrainingError(
			'invalid-request',
			'Multi-label tuning does not support binary-only scorers or threshold tuning.'
		);
	if (
		request.trialMetrics !== undefined &&
		(!request.trialMetrics ||
			typeof request.trialMetrics !== 'object' ||
			Array.isArray(request.trialMetrics) ||
			(request.trialMetrics.completeMetrics !== undefined &&
				typeof request.trialMetrics.completeMetrics !== 'boolean') ||
			(!classifier && !isRegressor(metricAlgorithm)))
	)
		throw new TrainingError(
			'invalid-request',
			'trialMetrics requires a supervised estimator and valid options.'
		);
	if (
		request.strategy.kind === 'hyperband' &&
		request.strategy.cooldownMs !== undefined &&
		(!Number.isFinite(request.strategy.cooldownMs) || request.strategy.cooldownMs < 0)
	)
		throw new TrainingError(
			'invalid-request',
			'cooldownMs must be a non-negative finite number.'
		);
	const configuredClassLabels =
		request.classLabels ??
		(request.targetAlgorithm === 'pca-pipeline'
			? (
					request.pipelineEstimator as
						{ readonly classLabels?: readonly unknown[] } | undefined
				)?.classLabels
			: request.targetAlgorithm === 'logistic-regression'
				? [0, 1]
				: undefined);
	if (
		request.targetAlgorithm === 'logistic-regression' &&
		request.data.targetCount !== (multiLabel ? configuredClassLabels!.length : 1)
	)
		throw new TrainingError(
			'invalid-request',
			multiLabel
				? 'Multi-label targetCount must match classLabels.'
				: 'Single-label targetCount must be one.'
		);
	if (
		(definition.task === 'classification' || definition.task === 'binary') &&
		!configuredClassLabels?.length &&
		request.targetAlgorithm !== 'logistic-regression' &&
		!(
			request.targetAlgorithm === 'pca-pipeline' &&
			request.pipelineEstimator?.algorithm === 'logistic-regression'
		)
	)
		throw new TrainingError('invalid-request', 'Classification tuning requires classLabels.');
	if (definition.task === 'binary' && configuredClassLabels?.length !== 2)
		throw new TrainingError(
			'invalid-request',
			'The selected tuning scorer requires binary classes.'
		);
	if (
		request.trialMetrics &&
		!multiLabel &&
		configuredClassLabels &&
		configuredClassLabels.length > 4096
	)
		throw new TrainingError('invalid-request', 'trialMetrics supports at most 4096 classes.');
	if (request.thresholdTuning !== undefined) {
		if (
			!request.thresholdTuning ||
			typeof request.thresholdTuning !== 'object' ||
			Array.isArray(request.thresholdTuning)
		)
			throw new TrainingError(
				'invalid-request',
				'thresholdTuning must be an options object.'
			);
		if (!classifier)
			throw new TrainingError('invalid-request', 'Threshold tuning requires a classifier.');
		if (
			![
				'accuracy',
				'balanced-accuracy',
				'recall-macro',
				'f1',
				'f1-macro',
				'precision-macro',
				'matthews-correlation'
			].includes(request.scoring)
		)
			throw new TrainingError(
				'invalid-request',
				'Threshold tuning requires one of these scorers: accuracy, balanced-accuracy, recall-macro, f1, f1-macro, precision-macro, matthews-correlation.'
			);
		if (configuredClassLabels?.length !== 2)
			throw new TrainingError(
				'invalid-request',
				'Threshold tuning requires exactly two class labels.'
			);
		if (
			request.thresholdTuning.positiveLabel !== undefined &&
			!configuredClassLabels.includes(request.thresholdTuning.positiveLabel)
		)
			throw new TrainingError(
				'invalid-request',
				'thresholdTuning.positiveLabel must be in classLabels.'
			);
		const logisticTarget =
			request.targetAlgorithm === 'logistic-regression' ||
			(request.targetAlgorithm === 'pca-pipeline' &&
				request.pipelineEstimator?.algorithm === 'logistic-regression');
		if (logisticTarget) {
			const baseOptions =
				request.targetAlgorithm === 'pca-pipeline'
					? {
							...((request.pipelineEstimator?.options ?? {}) as Record<
								string,
								unknown
							>),
							...((
								request.baseOptions as
									| { readonly estimatorOptions?: Record<string, unknown> }
									| undefined
							)?.estimatorOptions ?? {})
						}
					: (request.baseOptions as { readonly threshold?: unknown } | undefined);
			const thresholdKey =
				request.targetAlgorithm === 'pca-pipeline' ? 'estimator.threshold' : 'threshold';
			if (
				(baseOptions as { readonly threshold?: unknown } | undefined)?.threshold !==
					undefined ||
				thresholdKey in request.searchSpace
			)
				throw new TrainingError(
					'invalid-request',
					'Automatic threshold tuning cannot be combined with LogisticRegression threshold options.'
				);
		}
	}
	if (
		(request.scoring === 'log-loss' ||
			request.scoring === 'brier-score' ||
			((request.scoring === 'roc-auc' || request.scoring === 'average-precision') &&
				(configuredClassLabels?.length ?? 0) > 2)) &&
		(request.targetAlgorithm === 'support-vector-classifier' ||
			(request.targetAlgorithm === 'pca-pipeline' &&
				request.pipelineEstimator?.algorithm === 'support-vector-classifier'))
	) {
		const options =
			request.targetAlgorithm === 'pca-pipeline'
				? ({
						...((request.pipelineEstimator?.options ?? {}) as Record<string, unknown>),
						...((
							request.baseOptions as
								{ readonly estimatorOptions?: Record<string, unknown> } | undefined
						)?.estimatorOptions ?? {})
					} as { readonly probability?: unknown })
				: (request.baseOptions as { readonly probability?: unknown } | undefined);
		const probabilityDomain = (request.searchSpace as Readonly<Record<string, unknown>>)[
			request.targetAlgorithm === 'pca-pipeline' ? 'estimator.probability' : 'probability'
		] as { readonly kind?: string; readonly values?: readonly unknown[] } | undefined;
		const enabled = probabilityDomain
			? probabilityDomain.kind === 'categorical' &&
				Boolean(probabilityDomain.values?.length) &&
				probabilityDomain.values!.every((value) => value === true)
			: options?.probability === true;
		if (!enabled)
			throw new TrainingError(
				'invalid-request',
				'SVC log-loss requires probability: true in baseOptions or searchSpace.'
			);
	}
	if (request.thresholdTuning && metricAlgorithm === 'support-vector-classifier') {
		const options =
			request.targetAlgorithm === 'pca-pipeline'
				? ({
						...((request.pipelineEstimator?.options ?? {}) as Record<string, unknown>),
						...((
							request.baseOptions as
								{ readonly estimatorOptions?: Record<string, unknown> } | undefined
						)?.estimatorOptions ?? {})
					} as { readonly probability?: unknown })
				: (request.baseOptions as { readonly probability?: unknown } | undefined);
		const probabilityDomain = (request.searchSpace as Readonly<Record<string, unknown>>)[
			request.targetAlgorithm === 'pca-pipeline' ? 'estimator.probability' : 'probability'
		] as { readonly kind?: string; readonly values?: readonly unknown[] } | undefined;
		const enabled = probabilityDomain
			? probabilityDomain.kind === 'categorical' &&
				Boolean(probabilityDomain.values?.length) &&
				probabilityDomain.values!.every((value) => value === true)
			: options?.probability === true;
		if (!enabled)
			throw new TrainingError(
				'invalid-request',
				'SVC threshold tuning requires probability: true in baseOptions or searchSpace.'
			);
	}
}

/** Check whether a tuning target names a currently supported estimator.
 * @param algorithm - Untrusted target discriminator.
 * @returns True for an estimator in the public training API.
 * @throws This predicate does not throw.
 * @example
 * ```ts
 * const supported = isSupportedAlgorithm('linear-regression');
 * ```
 * @internal
 */
function isSupportedAlgorithm(
	algorithm: unknown
): algorithm is HyperparameterTuningTrainingRequest['targetAlgorithm'] {
	return (
		algorithm === 'linear-regression' ||
		algorithm === 'logistic-regression' ||
		algorithm === 'polynomial-regression' ||
		algorithm === 'mlp-regressor' ||
		algorithm === 'mlp-classifier' ||
		algorithm === 'k-means' ||
		algorithm === 'pca' ||
		algorithm === 'pca-pipeline' ||
		algorithm === 'decision-tree-classifier' ||
		algorithm === 'decision-tree-regressor' ||
		algorithm === 'k-neighbors-classifier' ||
		algorithm === 'k-neighbors-regressor' ||
		algorithm === 'gaussian-nb' ||
		algorithm === 'multinomial-nb' ||
		algorithm === 'bernoulli-nb' ||
		algorithm === 'support-vector-classifier' ||
		algorithm === 'support-vector-regressor'
	);
}

/** Identify classifier estimators for metric validation.
 * @param algorithm - Candidate estimator discriminator.
 * @returns True when the estimator predicts categorical labels.
 * @throws This predicate does not throw.
 * @example
 * ```ts
 * const isClassification = isClassifier('logistic-regression');
 * ```
 * @internal
 */
function isClassifier(algorithm: HyperparameterTuningTrainingRequest['targetAlgorithm']): boolean {
	return (
		algorithm.endsWith('-classifier') ||
		algorithm === 'logistic-regression' ||
		algorithm === 'gaussian-nb' ||
		algorithm === 'multinomial-nb' ||
		algorithm === 'bernoulli-nb'
	);
}

/** Identify regression estimators for metric validation.
 * @param algorithm - Candidate estimator discriminator.
 * @returns True when the estimator predicts continuous target values.
 * @throws This predicate does not throw.
 * @example
 * ```ts
 * const isRegression = isRegressor('linear-regression');
 * ```
 * @internal
 */
function isRegressor(algorithm: HyperparameterTuningTrainingRequest['targetAlgorithm']): boolean {
	return (
		algorithm === 'linear-regression' ||
		algorithm === 'polynomial-regression' ||
		algorithm === 'mlp-regressor' ||
		algorithm === 'decision-tree-regressor' ||
		algorithm === 'k-neighbors-regressor' ||
		algorithm === 'support-vector-regressor'
	);
}

/** Merge base estimator options with one seeded sample and forced rung settings.
 * @param request - Search definition and optional base options.
 * @param random - Seeded random source for the search domains.
 * @returns Complete candidate options for one trial.
 * @throws {TrainingError} If a search domain is malformed.
 * @example
 * ```ts
 * const options = candidateParameters(request, Math.random);
 * ```
 * @internal
 */
function candidateParameters(
	request: HyperparameterTuningTrainingRequest,
	random: () => number
): Readonly<Record<string, unknown>> {
	const sampled: Record<string, unknown> = {
		...request.baseOptions,
		...sampleSearchSpace(request.searchSpace, random)
	};
	if (
		request.strategy.kind === 'hyperband' &&
		(request.targetAlgorithm === 'linear-regression' ||
			request.targetAlgorithm === 'polynomial-regression') &&
		sampled.solver === undefined
	)
		return { ...sampled, solver: 'sgd' };
	return sampled;
}

function validateSolverSearchCompatibility(request: HyperparameterTuningTrainingRequest): void {
	const algorithm = request.targetAlgorithm;
	if (
		algorithm !== 'linear-regression' &&
		algorithm !== 'polynomial-regression' &&
		algorithm !== 'logistic-regression' &&
		algorithm !== 'mlp-classifier' &&
		algorithm !== 'mlp-regressor'
	)
		return;
	const baseOptions = (request.baseOptions ?? {}) as Readonly<Record<string, unknown>>;
	const searchSpace = request.searchSpace as Readonly<Record<string, unknown>>;
	const defaultSolver =
		request.strategy.kind === 'hyperband' &&
		(algorithm === 'linear-regression' || algorithm === 'polynomial-regression')
			? 'sgd'
			: algorithm === 'linear-regression' || algorithm === 'polynomial-regression'
				? 'ols'
				: algorithm === 'logistic-regression' ||
					  algorithm === 'mlp-classifier' ||
					  algorithm === 'mlp-regressor'
					? 'adam'
					: undefined;
	const solverValues = searchValues(
		searchSpace.solver,
		baseOptions.solver ?? defaultSolver,
		'solver'
	);
	const supportedSolvers =
		algorithm === 'linear-regression' || algorithm === 'polynomial-regression'
			? ['ols', 'sgd', 'adam']
			: algorithm === 'logistic-regression'
				? ['sgd', 'adam', 'lbfgs', 'coordinate_descent']
				: ['sgd', 'adam'];
	if (solverValues.some((solver) => !supportedSolvers.includes(String(solver))))
		throw new TrainingError(
			'invalid-request',
			`The ${algorithm} search includes an unsupported solver.`
		);
	if (
		request.strategy.kind === 'hyperband' &&
		(algorithm === 'linear-regression' || algorithm === 'polynomial-regression') &&
		solverValues.includes('ols')
	)
		throw new TrainingError(
			'invalid-request',
			'Hyperband LinearRegression and PolynomialRegression require an iterative solver.'
		);

	if (algorithm === 'logistic-regression') {
		const penaltyValues = searchValues(
			searchSpace.penalty,
			baseOptions.penalty ?? 'none',
			'penalty'
		);
		if (
			solverValues.includes('lbfgs') &&
			penaltyValues.some((penalty) => penalty !== 'none' && penalty !== 'l2')
		)
			throw new TrainingError(
				'invalid-request',
				'The search space can combine L-BFGS with an unsupported penalty.'
			);
		if (
			solverValues.some((solver) => solver === 'lbfgs' || solver === 'coordinate_descent') &&
			(searchSpace.learningRate !== undefined || baseOptions.learningRate !== undefined)
		)
			throw new TrainingError(
				'invalid-request',
				'L-BFGS and coordinate_descent do not accept learningRate; remove it or restrict solver to SGD/Adam.'
			);
	}

	if (
		solverValues.includes('adam') &&
		learningRateMayDiffer(searchSpace.learningRate, baseOptions.learningRate)
	)
		throw new TrainingError(
			'invalid-request',
			'The search space can assign an unsupported learningRate to Adam; Adam uses the fixed rate 0.001.'
		);
}

function searchValues(domain: unknown, fallback: unknown, option: string): readonly unknown[] {
	if (domain === undefined) return [fallback];
	if (domain && typeof domain === 'object') {
		const candidate = domain as { readonly kind?: unknown; readonly values?: unknown };
		if (candidate.kind === 'categorical' && Array.isArray(candidate.values))
			return candidate.values;
	}
	throw new TrainingError('invalid-request', `${option} search domains must be categorical.`);
}

function learningRateMayDiffer(domain: unknown, baseValue: unknown): boolean {
	if (domain === undefined) return baseValue !== undefined && baseValue !== 0.001;
	if (!domain || typeof domain !== 'object') return true;
	const candidate = domain as {
		readonly kind?: unknown;
		readonly values?: unknown;
		readonly min?: unknown;
		readonly max?: unknown;
	};
	if (candidate.kind === 'categorical' && Array.isArray(candidate.values))
		return candidate.values.some((value) => value !== 0.001);
	return candidate.min !== 0.001 || candidate.max !== 0.001;
}

/** Add the terminal Hyperband resource to the winner's effective options.
 * @param request - Search request that defines the strategy and target.
 * @param params - Sampled estimator options.
 * @param resource - Resource budget used for this evaluation, if any.
 * @returns Parameters that describe the winning fitted model.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const best = championParameters(request, params, 81);
 * ```
 * @internal
 */
function championParameters(
	request: HyperparameterTuningTrainingRequest,
	params: Readonly<Record<string, unknown>>,
	resource: number | undefined
): Readonly<Record<string, unknown>> {
	if (request.strategy.kind !== 'hyperband' || resource === undefined) return params;
	return request.targetAlgorithm === 'logistic-regression'
		? { ...params, maxIter: resource, nIterations: resource }
		: { ...params, maxIter: resource };
}

/** Sort completed trials by objective direction and stable trial identifier.
 * @param scoring - Metric that determines whether lower or higher is better.
 * @param left - First trial summary.
 * @param right - Second trial summary.
 * @returns Negative, zero, or positive comparison result.
 * @throws This comparator does not throw.
 * @example
 * ```ts
 * const order = compareTrials('r2', leftTrial, rightTrial);
 * ```
 * @internal
 */
function compareTrials(
	scoring: HyperparameterTuningTrainingRequest['scoring'],
	left: TuningTrialSummary,
	right: TuningTrialSummary
): number {
	const scoreDelta =
		(left.score ?? Number.POSITIVE_INFINITY) - (right.score ?? Number.POSITIVE_INFINITY);
	const ordered = SCORER_DEFINITIONS[scoring].direction === 'max' ? -scoreDelta : scoreDelta;
	return ordered || left.trialId - right.trialId;
}

/** Compare one candidate score against the incumbent score.
 * @param scoring - Metric that determines objective direction.
 * @param score - Candidate score.
 * @param best - Current best score.
 * @returns True when the candidate has a strictly better score.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const improved = isBetter('r2', 0.9, 0.8);
 * ```
 * @internal
 */
function isBetter(
	scoring: HyperparameterTuningTrainingRequest['scoring'],
	score: number,
	best: number
): boolean {
	return SCORER_DEFINITIONS[scoring].direction === 'max' ? score > best : score < best;
}

/** Run a FIFO work list with a bounded number of concurrent evaluator lanes.
 * @param items - Ordered work units.
 * @param concurrency - Maximum active operations.
 * @param operation - Asynchronous operation for one work unit.
 * @returns Results in the original work order.
 * @throws The first rejected operation after all active lanes settle.
 * @example
 * ```ts
 * const values = await mapConcurrent([1, 2], 2, async (value) => value * 2);
 * ```
 * @internal
 */
async function mapConcurrent<T, R>(
	items: readonly T[],
	concurrency: number,
	operation: (item: T) => Promise<R>
): Promise<R[]> {
	const results = new Array<R>(items.length);
	let next = 0;
	let stopScheduling = false;
	const workerCount = Math.min(items.length, Math.max(1, concurrency));
	const settled = await Promise.allSettled(
		Array.from({ length: workerCount }, async () => {
			while (!stopScheduling) {
				const index = next++;
				if (index >= items.length) return;
				try {
					results[index] = await operation(items[index]!);
				} catch (error) {
					stopScheduling = true;
					throw error;
				}
			}
		})
	);
	const failed = settled.find(
		(result): result is PromiseRejectedResult => result.status === 'rejected'
	);
	if (failed) throw failed.reason;
	return results;
}

/** Build the deterministic 32-bit PRNG used to sample one search.
 * @param seed - Caller-provided random seed.
 * @returns A function returning pseudo-random values in `[0, 1)`.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const random = createRandom(7);
 * ```
 * @internal
 */
function createRandom(seed: number): () => number {
	let state = Math.trunc(seed) >>> 0;
	return () => {
		state += 0x6d2b79f5;
		let value = state;
		value = Math.imul(value ^ (value >>> 15), value | 1);
		value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
		return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
	};
}

/** Stop a search when its caller has cancelled the run.
 * @param signal - Optional cancellation signal.
 * @returns Nothing when execution remains active.
 * @throws {DOMException} With name `AbortError` after cancellation.
 * @example
 * ```ts
 * throwIfAborted(signal);
 * ```
 * @internal
 */
function throwIfAborted(signal?: AbortSignal): void {
	if (signal?.aborted) throw createAbortError();
}

/** Score one fold's threshold samples at a fixed cutoff.
 * @param samples - The fold's validation probabilities and positive indicators.
 * @param scoring - Accuracy or F1 objective.
 * @param threshold - Cutoff; a row is predicted positive when its probability is `>=` it.
 * @returns The scorer value for that fold at the cutoff.
 * @throws This helper does not throw for valid samples.
 * @example
 * ```ts
 * const score = scoreThresholdSamples(samples, 'f1', 0.5);
 * ```
 * @internal
 */
function scoreThresholdSamples(
	samples: BinaryThresholdSamples,
	scoring: ThresholdTuningScoring,
	threshold: number
): number {
	scoring = canonicalScoring(scoring) as ThresholdTuningScoring;
	let truePositive = 0,
		falsePositive = 0,
		falseNegative = 0;
	for (let row = 0; row < samples.probabilities.length; row++) {
		const predicted = samples.probabilities[row]! >= threshold;
		const positive = samples.positiveTargets[row] === 1;
		if (predicted && positive) truePositive += 1;
		else if (predicted) falsePositive += 1;
		else if (positive) falseNegative += 1;
	}
	return binaryThresholdScore(
		scoring,
		truePositive,
		falsePositive,
		falseNegative,
		samples.probabilities.length
	);
}

/** Build one trial report without letting a report failure change the trial outcome.
 * @param build - Report constructor, called once after the trial score was computed.
 * @returns The report, or the failure message when a non-fatal, non-abort error was thrown.
 * @throws The original error when it is fatal or an abort.
 * @example
 * ```ts
 * const { report, error } = captureTrialReport(() => buildReport());
 * ```
 * @internal
 */
export function captureTrialReport<T>(build: () => T): { report?: T; error?: string } {
	try {
		return { report: build() };
	} catch (error) {
		if (isFatal(error) || isAbort(error)) throw error;
		return { error: error instanceof Error ? error.message : String(error) };
	}
}

/** Decide whether a failure should stop all remaining trials.
 * @param error - Candidate or infrastructure failure.
 * @returns True for storage, environment, protocol, startup, or memory failures.
 * @throws This predicate does not throw.
 * @example
 * ```ts
 * const fatal = isFatal(error);
 * ```
 * @internal
 */
export function isFatal(error: unknown): boolean {
	return (
		error instanceof TrainingError &&
		(error.code === 'storage-unavailable' ||
			error.code === 'environment-not-supported' ||
			error.code === 'worker-startup-failed' ||
			error.code === 'worker-crashed' ||
			error.code === 'worker-protocol-error' ||
			error.code === 'wasm-out-of-memory')
	);
}

/** Detect an abort error by its web-standard name.
 * @param error - Rejected operation value.
 * @returns True when the value is an `AbortError`.
 * @throws This predicate does not throw.
 * @example
 * ```ts
 * const cancelled = isAbort(error);
 * ```
 * @internal
 */
export function isAbort(error: unknown): boolean {
	return error instanceof Error && error.name === 'AbortError';
}

/** Yield during Hyperband cooldown and allow the caller to cancel the wait.
 * @param durationMs - Pause duration in milliseconds.
 * @param signal - Optional cancellation signal.
 * @returns A promise resolved after the pause.
 * @throws {DOMException} With name `AbortError` if cancelled before the pause ends.
 * @example
 * ```ts
 * await delay(100, signal);
 * ```
 * @internal
 */
function delay(durationMs: number, signal?: AbortSignal): Promise<void> {
	return new Promise((resolve, reject) => {
		if (signal?.aborted) return reject(createAbortError());
		const timeout = setTimeout(resolve, durationMs);
		signal?.addEventListener(
			'abort',
			() => {
				clearTimeout(timeout);
				reject(createAbortError());
			},
			{ once: true }
		);
	});
}
