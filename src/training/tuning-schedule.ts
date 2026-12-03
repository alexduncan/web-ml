import { TrainingError } from './errors';
import type { HyperbandStrategy, RandomSearchStrategy } from './types';

/**
 * Page-safe tuning schedule helpers shared by the Tuner, the orchestrator memory planner and the
 * training cost estimator. This module must not import orchestrator code.
 */

/** Rejection message for combining `multiClass: 'multinomial'` with `multiLabel: true`. */
export const MULTINOMIAL_MULTI_LABEL_MESSAGE =
	"multiClass 'multinomial' cannot be combined with multiLabel: multi-label targets use independent sigmoid outputs.";

/** Resolve the fixed indicator mode, with a categorical search domain taking precedence.
 * @param request - Estimator, fixed options and search domains.
 * @returns Whether the effective LogisticRegression target is multi-label.
 * @throws {TrainingError} If the domain is mixed, malformed or unsupported by a pipeline.
 * @example
 * ```ts
 * resolveTuningMultiLabel({ targetAlgorithm: 'logistic-regression', searchSpace: {} }); // false
 * ```
 * @internal
 */
export function resolveTuningMultiLabel(request: {
	readonly targetAlgorithm: string;
	readonly baseOptions?: unknown;
	readonly searchSpace: unknown;
	readonly pipelineEstimator?: { readonly algorithm: string; readonly options?: unknown };
}): boolean {
	const pipeline = request.targetAlgorithm === 'pca-pipeline';
	if (
		request.targetAlgorithm !== 'logistic-regression' &&
		!(pipeline && request.pipelineEstimator?.algorithm === 'logistic-regression')
	)
		return false;
	const base = request.baseOptions as
		| {
				readonly multiLabel?: unknown;
				readonly estimatorOptions?: { readonly multiLabel?: unknown };
		  }
		| undefined;
	const fixed = pipeline
		? (base?.estimatorOptions?.multiLabel ??
			(request.pipelineEstimator?.options as { readonly multiLabel?: unknown } | undefined)
				?.multiLabel)
		: base?.multiLabel;
	if (fixed !== undefined && typeof fixed !== 'boolean')
		throw new TrainingError('invalid-request', 'multiLabel must be boolean.');
	const fields = request.searchSpace as Readonly<Record<string, unknown>>;
	const name = pipeline ? 'estimator.multiLabel' : 'multiLabel';
	const domain = fields?.[name] as
		{ readonly kind?: unknown; readonly values?: readonly unknown[] } | undefined;
	let mode = fixed === true;
	if (domain !== undefined) {
		if (
			!domain ||
			domain.kind !== 'categorical' ||
			!Array.isArray(domain.values) ||
			!domain.values.length ||
			domain.values.some((value) => typeof value !== 'boolean' || value !== domain.values![0])
		)
			throw new TrainingError(
				'invalid-request',
				'multiLabel search domain must be nonempty and uniformly true or false.'
			);
		mode = domain.values[0] === true;
	}
	if (pipeline && mode)
		throw new TrainingError(
			'invalid-request',
			'Multi-label LogisticRegression is not supported by PCA pipelines.'
		);
	if (mode && !pipeline) {
		const fixedStrategy = (base as { readonly multiClass?: unknown } | undefined)?.multiClass;
		const strategyDomain = fields?.multiClass as
			{ readonly kind?: unknown; readonly values?: readonly unknown[] } | undefined;
		if (
			fixedStrategy === 'multinomial' ||
			(strategyDomain?.kind === 'categorical' &&
				Array.isArray(strategyDomain.values) &&
				strategyDomain.values.includes('multinomial'))
		)
			throw new TrainingError('invalid-request', MULTINOMIAL_MULTI_LABEL_MESSAGE);
	}
	return mode;
}

/** One Hyperband bracket. @internal */
export interface Bracket {
	readonly initialTrials: number;
	readonly budgets: readonly number[];
}

/**
 * Generate the standard full-Hyperband bracket schedule.
 *
 * @param strategy - Resource range and reduction factor.
 * @returns Brackets ordered from broad, low-resource search to narrow, high-resource search.
 * @throws {TrainingError} If the resource range or reduction factor is invalid.
 * @example
 * ```ts
 * const brackets = hyperbandBrackets({ kind: 'hyperband', maxResource: 81 });
 * ```
 * @internal
 */
export function hyperbandBrackets(strategy: HyperbandStrategy): readonly Bracket[] {
	const minimum = strategy.minResource ?? 1;
	const maximum = strategy.maxResource;
	const factor = hyperbandEta(strategy);
	if (!Number.isSafeInteger(minimum) || minimum < 1)
		throw new TrainingError('invalid-request', 'minResource must be a positive integer.');
	if (!Number.isSafeInteger(maximum) || maximum < minimum)
		throw new TrainingError(
			'invalid-request',
			'maxResource must be an integer >= minResource.'
		);
	if (!Number.isSafeInteger(factor) || factor < 2)
		throw new TrainingError('invalid-request', 'eta must be an integer >= 2.');
	const maxBracket = Math.floor(Math.log(maximum / minimum) / Math.log(factor));
	const totalBudget = (maxBracket + 1) * maximum;
	const brackets: Bracket[] = [];
	for (let bracket = maxBracket; bracket >= 0; bracket -= 1) {
		const initialTrials = Math.max(
			1,
			Math.ceil(((totalBudget / maximum) * Math.pow(factor, bracket)) / (bracket + 1))
		);
		const initialResource = maximum / Math.pow(factor, bracket);
		const budgets = Array.from({ length: bracket + 1 }, (_, rung) =>
			Math.min(
				maximum,
				Math.max(minimum, Math.ceil(initialResource * Math.pow(factor, rung)))
			)
		);
		brackets.push({ initialTrials, budgets });
	}
	return brackets;
}

/** Resolve Hyperband's default reduction factor.
 * @param strategy - Hyperband settings.
 * @returns The requested factor or the default value of three.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const reduction = hyperbandEta({ kind: 'hyperband', maxResource: 81 });
 * ```
 * @internal
 */
export function hyperbandEta(strategy: HyperbandStrategy): number {
	return strategy.eta ?? 3;
}

/** Evaluations of one search that share a resource budget. @internal */
export interface PlannedEvaluationGroup {
	/** Added Hyperband resource (iteration limit) of each evaluation, or `undefined` for random search. */
	readonly resource: number | undefined;
	/** Evaluations scheduled at this resource when no trial fails. */
	readonly count: number;
}

/** List the evaluations a search strategy schedules when no trial fails, grouped by resource.
 * @param strategy - Random search or Hyperband settings.
 * @returns One group of `nTrials` evaluations for random search, or one group per Hyperband rung.
 * @throws {TrainingError} If a Hyperband resource range or reduction factor is invalid.
 * @example
 * ```ts
 * plannedEvaluationGroups({ kind: 'random-search', nTrials: 4 }); // [{ resource: undefined, count: 4 }]
 * ```
 * @internal
 */
export function plannedEvaluationGroups(
	strategy: RandomSearchStrategy | HyperbandStrategy
): readonly PlannedEvaluationGroup[] {
	if (strategy.kind === 'random-search')
		return [{ resource: undefined, count: strategy.nTrials }];
	const factor = hyperbandEta(strategy);
	return hyperbandBrackets(strategy).flatMap((bracket) =>
		bracket.budgets.map((resource, rung) => ({
			resource,
			count: Math.max(1, Math.ceil(bracket.initialTrials / Math.pow(factor, rung)))
		}))
	);
}

/** Count the evaluations a search strategy schedules when no trial fails.
 * @param strategy - Random search or Hyperband settings.
 * @returns `nTrials` for random search, or the sum of every bracket's rung sizes for Hyperband.
 * @throws {TrainingError} If a Hyperband resource range or reduction factor is invalid.
 * @example
 * ```ts
 * plannedTuningEvaluations({ kind: 'hyperband', maxResource: 9, eta: 3 }); // 23
 * ```
 * @internal
 */
export function plannedTuningEvaluations(
	strategy: RandomSearchStrategy | HyperbandStrategy
): number {
	if (strategy.kind === 'random-search') return strategy.nTrials;
	return plannedEvaluationGroups(strategy).reduce((total, group) => total + group.count, 0);
}
