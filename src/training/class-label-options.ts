import { compareClassificationLabels } from '../metrics/labels';
import {
	classPriorProblem,
	effectivePriorOption,
	hasPlainRecordPrototype,
	resolveClassPrior
} from '../models/bayesian/class-prior';
import type { ClassificationLabel } from '../types';
import { TrainingError } from './errors';

/**
 * Own-property lookup that never reaches the prototype chain, so entries named
 * `constructor`, `toString` or `__proto__` behave like any other label key.
 *
 * @internal
 */
function hasOwn(value: object, key: string): boolean {
	return Object.prototype.hasOwnProperty.call(value, key);
}

function invalid(message: string): TrainingError {
	return new TrainingError('invalid-request', message);
}

/**
 * Read the weight a label-keyed record assigns to one class.
 *
 * @param record - Validated own-key weight record.
 * @param label - Original class label, matched through `String(label)`.
 * @returns The own weight, or `undefined` when the class is not listed.
 * @throws This function does not throw.
 * @example
 * ```ts
 * ownClassWeight({ blue: 2 }, 'blue') // 2
 * ownClassWeight({}, 'constructor') // undefined
 * ```
 * @internal
 */
export function ownClassWeight(
	record: Readonly<Record<string, number>>,
	label: ClassificationLabel
): number | undefined {
	const key = String(label);
	return hasOwn(record, key) ? record[key] : undefined;
}

/**
 * Validate a label-keyed class-weight record and, when the declared vocabulary is known, its keys.
 *
 * Accepts `null`, `undefined` and `'balanced'` without inspection. A record must have the
 * submission realm's `Object.prototype` or `null` as its immediate prototype, and every own
 * enumerable string key must carry a positive finite weight. When `labels` is supplied each key
 * must equal `String(label)` for exactly one declared label.
 *
 * @param classWeight - Option value as originally supplied.
 * @param labels - Complete declared class vocabulary, when it is known.
 * @param name - Option name used in error messages.
 * @returns Nothing.
 * @throws {TrainingError} With `invalid-request` for an unsupported representation, unknown or
 * ambiguous key, or a non-positive or non-finite weight.
 * @example
 * ```ts
 * assertClassWeight({ '10': 2, blue: 3, true: 1.5 }, [10, 'blue', true])
 * ```
 * @internal
 */
export function assertClassWeight(
	classWeight: unknown,
	labels?: readonly ClassificationLabel[],
	name = 'classWeight'
): void {
	if (classWeight === undefined || classWeight === null || classWeight === 'balanced') return;
	if (typeof classWeight !== 'object' || Array.isArray(classWeight))
		throw invalid(`${name} must be 'balanced', a label-to-weight record, or null.`);
	if (!hasPlainRecordPrototype(classWeight))
		throw invalid(
			`${name} must be a plain object or a null-prototype record, not a Map or class instance.`
		);
	const record = classWeight as Readonly<Record<string, unknown>>;
	for (const key of Object.keys(record)) {
		const weight = record[key];
		if (typeof weight !== 'number' || !Number.isFinite(weight) || weight <= 0)
			throw invalid(`${name} for ${key} must be a positive finite number.`);
		if (labels === undefined) continue;
		let matches = 0;
		for (const label of labels) if (String(label) === key) matches += 1;
		if (matches === 0) throw invalid(`${name} contains unknown class label ${key}.`);
		if (matches > 1)
			throw invalid(`${name} key ${key} matches more than one declared class label.`);
	}
}

/**
 * Validate an explicit class-prior array or record.
 *
 * @param values - Option value as supplied.
 * @param name - Option name used in error messages.
 * @param labels - Complete class vocabulary, when it is known.
 * @returns Nothing.
 * @throws {TrainingError} With `invalid-request` for malformed priors or invalid label keys.
 * @example
 * ```ts
 * assertPriors([0.8, 0.2], 'priors')
 * ```
 * @internal
 */
export function assertPriors(
	values: unknown,
	name: string,
	labels?: readonly ClassificationLabel[] | null
): void {
	const problem = classPriorProblem(values, name, labels ?? null);
	if (problem !== null) throw invalid(problem);
}

/**
 * Order the distinct observed labels of a fitting subset on the portable class axis.
 *
 * @param classLabels - Declared label for each zero-based encoded target.
 * @param codes - Encoded targets (or any iterable of codes) present in the fitting rows.
 * @returns Distinct original labels in `compareClassificationLabels` order.
 * @throws {TrainingError} With `invalid-request` for a code outside the declared vocabulary.
 * @example
 * ```ts
 * observedClassAxis([10, 2], [0, 1, 1]) // [2, 10]
 * ```
 * @internal
 */
export function observedClassAxis(
	classLabels: readonly ClassificationLabel[],
	codes: Iterable<number>
): ClassificationLabel[] {
	const seen = new Set<ClassificationLabel>();
	for (const code of codes) {
		const label = classLabels[code];
		if (label === undefined) throw invalid('Encoded targets must index into classLabels.');
		seen.add(label);
	}
	try {
		return [...seen].sort(compareClassificationLabels);
	} catch (error) {
		throw invalid(error instanceof Error ? error.message : String(error));
	}
}

/**
 * Check explicit Naive Bayes priors against the observed classes of one fitting subset.
 *
 * @param algorithm - Effective estimator algorithm.
 * @param options - Estimator options for this fit.
 * @param classLabels - Declared label vocabulary.
 * @param codes - Encoded targets of the fitting subset.
 * @param context - Description of the subset used in error messages.
 * @returns Nothing.
 * @throws {TrainingError} With `invalid-request` for malformed priors or a length that differs
 * from the number of distinct observed classes.
 * @example
 * ```ts
 * assertObservedPriors('gaussian-nb', { priors: [0.5, 0.5] }, ['a', 'b'], [0, 1], 'fold 0')
 * ```
 * @internal
 */
export function assertObservedPriors(
	algorithm: string,
	options: Readonly<Record<string, unknown>> | undefined,
	classLabels: readonly ClassificationLabel[] | undefined,
	codes: Iterable<number>,
	context: string
): void {
	if (!isNaiveBayes(algorithm)) return;
	const { name, value } = effectivePriorOption(algorithm, options);
	if (value === undefined || value === null) return;
	if (classLabels === undefined) {
		assertPriors(value, name);
		return;
	}
	const observed = observedClassAxis(classLabels, codes);
	if (observed.length < 2)
		throw invalid(`${algorithm} requires at least two observed classes in the ${context}.`);
	try {
		resolveClassPrior(value, name, observed, classLabels, context);
	} catch (error) {
		throw invalid(error instanceof Error ? error.message : String(error));
	}
}

/**
 * Resolve the single class axis of a classification PCA pipeline from an outer and an embedded
 * declaration.
 *
 * @param outer - The enclosing tuning or cross-validation `classLabels`, when supplied.
 * @param embedded - The embedded estimator's `classLabels`, when supplied.
 * @returns The one declared axis, or `undefined` when neither was supplied.
 * @throws {TrainingError} With `invalid-request` when both are supplied but differ in length,
 * order or label type.
 * @example
 * ```ts
 * resolvePipelineClassAxis(['A', 'B'], undefined) // ['A', 'B']
 * resolvePipelineClassAxis(['A', 'B'], ['B', 'A']) // throws
 * ```
 * @internal
 */
export function resolvePipelineClassAxis(
	outer: readonly ClassificationLabel[] | undefined,
	embedded: readonly ClassificationLabel[] | undefined
): readonly ClassificationLabel[] | undefined {
	for (const declared of [outer, embedded] as readonly unknown[])
		if (declared !== undefined && !Array.isArray(declared))
			throw invalid('classLabels must be an array of labels.');
	if (outer === undefined) return embedded;
	if (embedded === undefined) return outer;
	if (outer.length !== embedded.length || outer.some((label, index) => label !== embedded[index]))
		throw invalid(
			'classLabels conflict: the outer declaration and the embedded estimator must list the same labels in the same order.'
		);
	return outer;
}

interface OriginalClassOptionRequest {
	readonly algorithm?: unknown;
	readonly options?: unknown;
	readonly baseOptions?: unknown;
	readonly searchSpace?: unknown;
	readonly pipelineEstimator?: unknown;
	readonly estimator?: unknown;
	readonly targetAlgorithm?: unknown;
	readonly classLabels?: unknown;
}

function isRecord(value: unknown): value is Readonly<Record<string, unknown>> {
	return typeof value === 'object' && value !== null;
}

function hasWeightedFamily(algorithm: unknown): boolean {
	return (
		algorithm === 'logistic-regression' ||
		algorithm === 'support-vector-classifier' ||
		algorithm === 'decision-tree-classifier'
	);
}

function isNaiveBayes(algorithm: unknown): algorithm is Parameters<typeof effectivePriorOption>[0] {
	return (
		algorithm === 'gaussian-nb' ||
		algorithm === 'multinomial-nb' ||
		algorithm === 'bernoulli-nb'
	);
}

function priorOptionNames(
	algorithm: Parameters<typeof effectivePriorOption>[0]
): readonly ('classPrior' | 'priors')[] {
	return algorithm === 'gaussian-nb'
		? ['classPrior', 'priors']
		: [effectivePriorOption(algorithm, undefined).name];
}

function declaredAxis(value: unknown): readonly ClassificationLabel[] | undefined {
	if (value === undefined) return undefined;
	if (!Array.isArray(value)) throw invalid('classLabels must be an array of labels.');
	return value as readonly ClassificationLabel[];
}

/** Check one option bag's metadata-only class options against a declared vocabulary. */
function assertDeclaredOptions(
	algorithm: unknown,
	options: unknown,
	labels: readonly ClassificationLabel[] | undefined
): void {
	if (!isRecord(options)) return;
	if (hasWeightedFamily(algorithm)) assertClassWeight(options.classWeight, labels);
	if (isNaiveBayes(algorithm))
		for (const name of priorOptionNames(algorithm)) assertPriors(options[name], name, labels);
}

/**
 * Check the options of an original (not yet copied) request before any data is read: the
 * representations serialisation would erase (weight-record prototypes), conflicting PCA-pipeline
 * label axes, and, when a class axis is declared, weight keys against that axis and the shape of
 * explicit Naive Bayes priors. Checks that need the observed targets stay with the caller.
 *
 * @param request - Training, tuning, cross-validation or pipeline request exactly as submitted.
 * @returns Nothing.
 * @throws {TrainingError} With `invalid-request` for an unsupported weight-record representation,
 * an unknown or ambiguous weight key, malformed priors, a non-array `classLabels`, or conflicting
 * outer and embedded class axes.
 * @example
 * ```ts
 * assertOriginalClassOptions({ algorithm: 'logistic-regression', options: { classWeight: new Map() } })
 * ```
 * @internal
 */
export function assertOriginalClassOptions(request: OriginalClassOptionRequest): void {
	const algorithm = request.algorithm;
	if (algorithm === 'pca-pipeline' && isRecord(request.estimator)) {
		const estimator = request.estimator;
		assertDeclaredOptions(
			estimator.algorithm,
			estimator.options,
			resolvePipelineClassAxis(
				request.classLabels as readonly ClassificationLabel[] | undefined,
				estimator.classLabels as readonly ClassificationLabel[] | undefined
			)
		);
		return;
	}
	if (algorithm !== 'hyperparameter-tuning') {
		assertDeclaredOptions(algorithm, request.options, declaredAxis(request.classLabels));
		return;
	}
	const target = request.targetAlgorithm;
	const pipeline = target === 'pca-pipeline';
	const estimator = isRecord(request.pipelineEstimator) ? request.pipelineEstimator : undefined;
	const effective = pipeline ? estimator?.algorithm : target;
	const labels = pipeline
		? resolvePipelineClassAxis(
				request.classLabels as readonly ClassificationLabel[] | undefined,
				estimator?.classLabels as readonly ClassificationLabel[] | undefined
			)
		: declaredAxis(request.classLabels);
	if (pipeline) assertDeclaredOptions(effective, estimator?.options, labels);
	const weighted = hasWeightedFamily(effective);
	const fields = weighted
		? ['classWeight']
		: isNaiveBayes(effective)
			? priorOptionNames(effective)
			: [];
	if (fields.length === 0) return;
	const base = isRecord(request.baseOptions) ? request.baseOptions : undefined;
	if (base) assertDeclaredOptions(effective, pipeline ? base.estimatorOptions : base, labels);
	const searchSpace = request.searchSpace;
	if (!isRecord(searchSpace)) return;
	for (const field of fields) {
		const domain = searchSpace[pipeline ? `estimator.${field}` : field];
		if (isRecord(domain) && Array.isArray(domain.values))
			for (const value of domain.values as readonly unknown[])
				assertDeclaredOptions(effective, { [field]: value }, labels);
	}
}

/**
 * Enumerate the explicit Naive Bayes prior option bags a tuning-style request can fit.
 *
 * @param request - Tuning or nested cross-validation request exactly as submitted.
 * @returns The effective Naive Bayes algorithm and one option bag for the base options plus one
 * per categorical prior domain value, or `undefined` when the estimator is not Naive Bayes.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * priorCandidates({ targetAlgorithm: 'gaussian-nb', baseOptions: { priors: [0.5, 0.5] } })
 * ```
 * @internal
 */
export function priorCandidates(request: OriginalClassOptionRequest):
	| {
			readonly algorithm: string;
			readonly candidates: readonly Readonly<Record<string, unknown>>[];
	  }
	| undefined {
	const pipeline = request.targetAlgorithm === 'pca-pipeline';
	const estimator = isRecord(request.pipelineEstimator) ? request.pipelineEstimator : undefined;
	const algorithm = pipeline ? estimator?.algorithm : request.targetAlgorithm;
	if (!isNaiveBayes(algorithm)) return undefined;
	const bag = (value: unknown): Record<string, unknown> => (isRecord(value) ? { ...value } : {});
	const base = {
		...(pipeline ? bag(estimator?.options) : {}),
		...(pipeline
			? bag(isRecord(request.baseOptions) ? request.baseOptions.estimatorOptions : undefined)
			: bag(request.baseOptions))
	};
	const candidates: Record<string, unknown>[] = [base];
	const searchSpace = request.searchSpace;
	if (isRecord(searchSpace)) {
		const domains = new Map(
			priorOptionNames(algorithm).map((name) => {
				const domain = searchSpace[pipeline ? `estimator.${name}` : name];
				const values: readonly unknown[] =
					isRecord(domain) &&
					domain.kind === 'categorical' &&
					Array.isArray(domain.values)
						? domain.values
						: [];
				return [name, values] as const;
			})
		);
		for (const [name, values] of domains)
			for (const value of values) candidates.push({ ...base, [name]: value });
		// A null primary candidate allows an alias candidate to control the fit.
		if (domains.get('classPrior')?.includes(null))
			for (const value of domains.get('priors') ?? [])
				candidates.push({ ...base, classPrior: null, priors: value });
	}
	return { algorithm, candidates };
}
