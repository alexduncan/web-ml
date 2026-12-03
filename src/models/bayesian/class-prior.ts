import type { ClassificationLabel } from '../../types';

type NaiveBayesAlgorithm = 'gaussian-nb' | 'multinomial-nb' | 'bernoulli-nb';

/** Test the immediate prototype of an option record. @internal */
export function hasPlainRecordPrototype(value: object): boolean {
	const prototype = Object.getPrototypeOf(value) as unknown;
	return prototype === Object.prototype || prototype === null;
}

/** Select the prior option that controls a fit. @internal */
export function effectivePriorOption(
	algorithm: NaiveBayesAlgorithm,
	options: object | undefined
): { name: 'classPrior' | 'priors'; value: unknown } {
	const bag = options as Readonly<Record<string, unknown>> | undefined;
	const primary = bag?.classPrior;
	if (algorithm === 'gaussian-nb' && (primary === undefined || primary === null))
		return { name: 'priors', value: bag?.priors };
	return { name: 'classPrior', value: primary };
}

function isPrior(value: unknown): value is number {
	return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

function allZeroProblem(name: string, context?: string): string {
	const suffix = context === undefined ? '' : ` in the ${context}`;
	return `${name} must contain at least one positive value for the observed classes${suffix}.`;
}

function priorKeyProblem(
	keys: readonly string[],
	axis: readonly ClassificationLabel[],
	name: string
): string | null {
	const counts = new Map<string, number>();
	for (const label of axis) {
		const key = String(label);
		counts.set(key, (counts.get(key) ?? 0) + 1);
	}
	const unknown = keys.find((key) => !counts.has(key));
	if (unknown !== undefined) return `${name} key "${unknown}" does not match a class label.`;
	const ambiguous = keys.find((key) => (counts.get(key) ?? 0) > 1);
	if (ambiguous !== undefined)
		return `${name} key "${ambiguous}" matches more than one class label.`;
	return null;
}

/** Validate a request's prior representation, values and known keys. @internal */
export function classPriorProblem(
	value: unknown,
	name: string,
	axis: readonly ClassificationLabel[] | null
): string | null {
	if (value === undefined || value === null) return null;
	const invalidValue = `${name} must contain only finite non-negative numbers.`;
	if (Array.isArray(value)) {
		const entries: readonly unknown[] = value;
		if (entries.length < 2) return `${name} must contain at least two values.`;
		for (let index = 0; index < entries.length; index += 1)
			if (!Object.prototype.hasOwnProperty.call(entries, index))
				return `${name} must not be sparse.`;
		if (!entries.every(isPrior)) return invalidValue;
		return entries.some((entry) => entry > 0) ? null : allZeroProblem(name);
	}
	if (typeof value !== 'object' || !hasPlainRecordPrototype(value))
		return `${name} must be an array of numbers, a plain record or null.`;
	const keys = Object.keys(value);
	if (keys.length === 0) return `${name} must contain at least one key.`;
	const entries = Object.values(value) as readonly unknown[];
	if (!entries.every(isPrior)) return invalidValue;
	const keyProblem = axis === null ? null : priorKeyProblem(keys, axis, name);
	if (keyProblem !== null) return keyProblem;
	return entries.some((entry) => entry > 0) ? null : allZeroProblem(name);
}

/** Copy explicit priors in fitted class order. @internal */
export function resolveClassPrior(
	value: unknown,
	name: string,
	observed: readonly ClassificationLabel[],
	axis: readonly ClassificationLabel[],
	context?: string
): Float64Array | null {
	const problem = classPriorProblem(value, name, axis);
	if (problem !== null)
		throw new Error(problem === allZeroProblem(name) ? allZeroProblem(name, context) : problem);
	if (value === undefined || value === null) return null;
	const suffix = context === undefined ? '' : ` in the ${context}`;
	if (Array.isArray(value)) {
		if (value.length !== observed.length)
			throw new Error(
				`${name} must contain one value for each of the ${observed.length} observed classes${suffix}.`
			);
		return Float64Array.from(value as readonly number[]);
	}
	const record = value as Readonly<Record<string, number>>;
	const resolved = Float64Array.from(observed, (label) => {
		const key = String(label);
		const prior = Object.prototype.propertyIsEnumerable.call(record, key)
			? record[key]
			: undefined;
		if (prior === undefined)
			throw new Error(`${name} has no entry for class label "${key}"${suffix}.`);
		return prior;
	});
	if (!resolved.some((entry) => entry > 0)) throw new Error(allZeroProblem(name, context));
	return resolved;
}
