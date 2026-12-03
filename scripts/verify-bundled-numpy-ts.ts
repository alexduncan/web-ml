import { readdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import type {
	DecisionTreeClassifier,
	DecisionTreeRegressor,
	MLPClassifier,
	MLPRegressor,
	evaluateRegression
} from '../index';

/** numpy-ts input-check message; one copy of numpy-ts contributes one occurrence. */
const MESSAGE_MARKER = 'Wrap plain arrays and scalars with np.array(';
/** Bundler path comment of the prebuilt browser copy behind the root `numpy-ts` specifier. */
const BROWSER_COPY_MARKER = 'numpy-ts/dist/numpy-ts.browser.js';
const TOLERANCE = 1e-12;

function countOccurrences(contents: string, needle: string): number {
	let count = 0;
	for (let at = contents.indexOf(needle); at !== -1; at = contents.indexOf(needle, at + 1))
		count++;
	return count;
}

/**
 * Report built artifacts that contain more than one bundled `numpy-ts` copy.
 * @param artifacts - Artifact paths and text contents.
 * @returns One problem per violation; an empty array means pass.
 * @throws Never.
 * @example
 * ```ts
 * findNumpyTsDuplication([{ path: 'dist/index.js', contents: 'Wrap plain arrays and scalars with np.array(' }]); // []
 * ```
 */
export function findNumpyTsDuplication(
	artifacts: ReadonlyArray<{ readonly path: string; readonly contents: string }>
): string[] {
	const problems: string[] = [];
	for (const { path, contents } of artifacts) {
		const copies = countOccurrences(contents, MESSAGE_MARKER);
		if (copies > 1)
			problems.push(
				`${path} contains ${copies} numpy-ts copies (input-check message found ${copies} times); import numpy-ts only through numpy-ts/core.`
			);
		if (contents.includes(BROWSER_COPY_MARKER))
			problems.push(
				`${path} bundles the numpy-ts browser copy (${BROWSER_COPY_MARKER}); import numpy-ts only through numpy-ts/core.`
			);
	}
	for (const { path, contents } of artifacts) {
		if (!path.endsWith('dist/index.js')) continue;
		const copies = countOccurrences(contents, MESSAGE_MARKER);
		if (copies === 0)
			problems.push(
				`${path}: numpy-ts input-check marker "${MESSAGE_MARKER}" was not found; the verifier needs updating for the installed numpy-ts.`
			);
	}
	return problems;
}

type State = Record<string, unknown>;
interface RestoredEstimator {
	predict(X: number[][]): unknown;
	predictProba?(X: number[][]): unknown;
}

/** Members of the package entry that the functional comparison uses. */
export interface BundleEntry {
	readonly DecisionTreeClassifier: { fromJSON(state: State): RestoredEstimator };
	readonly DecisionTreeRegressor: { fromJSON(state: State): RestoredEstimator };
	readonly MLPClassifier: { fromJSON(state: State): RestoredEstimator };
	readonly MLPRegressor: { fromJSON(state: State): RestoredEstimator };
	readonly evaluateRegression: typeof evaluateRegression;
}

/** Source entry: a {@link BundleEntry} whose estimators can also be fitted synchronously. */
export interface SourceBundleEntry extends BundleEntry {
	readonly DecisionTreeClassifier: typeof DecisionTreeClassifier;
	readonly DecisionTreeRegressor: typeof DecisionTreeRegressor;
	readonly MLPClassifier: typeof MLPClassifier;
	readonly MLPRegressor: typeof MLPRegressor;
}

const FEATURES: number[][] = Array.from({ length: 18 }, (_, row) => [
	(row * 7) % 11,
	Math.sin(row) * 3 + (row % 3)
]);
const LABELS: number[] = FEATURES.map((_, row) => row % 3);
const TARGETS: number[] = FEATURES.map(([a, b]) => 0.5 * a! - 0.25 * b! + 1);

type Flat = readonly unknown[];

function flatten(value: unknown): Flat {
	if (Array.isArray(value)) return value;
	if (
		value !== null &&
		typeof value === 'object' &&
		'size' in value &&
		'iget' in value &&
		typeof value.size === 'number' &&
		typeof value.iget === 'function'
	) {
		const out: unknown[] = [];
		for (let i = 0; i < value.size; i++) out.push(value.iget(i));
		return out;
	}
	throw new Error('prediction is neither an array nor a tensor');
}

function describeValue(value: unknown): string {
	return value instanceof Error ? value.message : String(value);
}

function diffNumbers(left: Flat, right: Flat, exact: boolean): string | null {
	if (left.length !== right.length)
		return `length ${left.length} differs from source length ${right.length}`;
	for (let i = 0; i < left.length; i++) {
		const a = left[i],
			b = right[i];
		const bothNumeric =
			(typeof a === 'number' || typeof a === 'bigint') &&
			(typeof b === 'number' || typeof b === 'bigint');
		const same =
			!exact && bothNumeric
				? Math.abs(Number(a) - Number(b)) <= TOLERANCE || Object.is(Number(a), Number(b))
				: Object.is(a, b);
		if (!same) return `value ${String(a)} at ${i} differs from source value ${String(b)}`;
	}
	return null;
}

/** Typed-array metric values, such as `perOutput` fields. */
function isTypedArrayView(value: unknown): value is ArrayLike<number> {
	return ArrayBuffer.isView(value);
}

function diffMetrics(path: string, bundled: unknown, source: unknown): string | null {
	if (typeof source === 'number' && typeof bundled === 'number')
		return Math.abs(source - bundled) <= TOLERANCE || Object.is(source, bundled)
			? null
			: `${path} ${bundled} differs from source ${source}`;
	if (isTypedArrayView(source) && isTypedArrayView(bundled))
		return diffNumbers(Array.from(bundled), Array.from(source), false);
	if (
		source !== null &&
		bundled !== null &&
		typeof source === 'object' &&
		typeof bundled === 'object'
	) {
		const sourceRecord = source as Record<string, unknown>;
		const bundledRecord = bundled as Record<string, unknown>;
		for (const key of new Set([...Object.keys(sourceRecord), ...Object.keys(bundledRecord)])) {
			const problem = diffMetrics(`${path}.${key}`, bundledRecord[key], sourceRecord[key]);
			if (problem) return problem;
		}
		return null;
	}
	return Object.is(source, bundled)
		? null
		: `${path} ${String(bundled)} differs from source ${String(source)}`;
}

/**
 * Fit each estimator from source, restore it through the bundled entry from its JSON state and
 * compare predictions and `evaluateRegression` with source.
 * @param source - The source entry (`index.ts`), whose estimators expose `fitInternal`.
 * @param bundled - The entry under test (`dist/index.js`).
 * @returns One problem per estimator method or metric that throws or diverges; empty means pass.
 * @throws Never. Failures in either entry are reported as problems.
 * @example
 * ```ts
 * const problems = compareBundledPredictions(sourceEntry, sourceEntry); // []
 * ```
 */
export function compareBundledPredictions(
	source: SourceBundleEntry,
	bundled: BundleEntry
): string[] {
	const problems: string[] = [];
	const entries: Array<{
		name: 'DecisionTreeClassifier' | 'DecisionTreeRegressor' | 'MLPClassifier' | 'MLPRegressor';
		proba: boolean;
		exact: boolean;
		fit: () => RestoredEstimator & { toJSON(): State };
	}> = [
		{
			name: 'DecisionTreeClassifier',
			proba: true,
			exact: true,
			fit: () => new source.DecisionTreeClassifier().fitInternal(FEATURES, LABELS)
		},
		{
			name: 'DecisionTreeRegressor',
			proba: false,
			exact: false,
			fit: () => new source.DecisionTreeRegressor().fitInternal(FEATURES, TARGETS)
		},
		{
			name: 'MLPClassifier',
			proba: true,
			exact: true,
			fit: () =>
				new source.MLPClassifier({
					hiddenLayerSizes: [4],
					maxIter: 20,
					randomState: 7
				}).fitInternal(FEATURES, LABELS)
		},
		{
			name: 'MLPRegressor',
			proba: false,
			exact: false,
			fit: () =>
				new source.MLPRegressor({
					hiddenLayerSizes: [4],
					maxIter: 20,
					randomState: 7
				}).fitInternal(FEATURES, TARGETS)
		}
	];
	for (const { name, proba, exact, fit } of entries) {
		let fitted: RestoredEstimator & { toJSON(): State };
		let restored: RestoredEstimator;
		try {
			fitted = fit();
			const state: State = JSON.parse(JSON.stringify(fitted.toJSON()));
			restored = bundled[name].fromJSON(state);
		} catch (error) {
			problems.push(`${name}.fromJSON failed: ${describeValue(error)}`);
			continue;
		}
		for (const method of proba
			? (['predict', 'predictProba'] as const)
			: (['predict'] as const)) {
			try {
				const expected = flatten(fitted[method]!(FEATURES));
				const actual = flatten(restored[method]!(FEATURES));
				const problem = diffNumbers(actual, expected, method === 'predict' ? exact : false);
				if (problem) problems.push(`${name}.${method} diverges: ${problem}`);
			} catch (error) {
				problems.push(`${name}.${method} threw: ${describeValue(error)}`);
			}
		}
	}
	const input = {
		yTrue: Float64Array.from([1, 2, 3, 4.5]),
		yPred: Float64Array.from([1.1, 1.9, 3.4, 4]),
		sampleCount: 4,
		outputCount: 1
	};
	try {
		const problem = diffMetrics(
			'evaluateRegression',
			bundled.evaluateRegression(input),
			source.evaluateRegression(input)
		);
		if (problem) problems.push(`evaluateRegression diverges: ${problem}`);
	} catch (error) {
		problems.push(`evaluateRegression threw: ${describeValue(error)}`);
	}
	return problems;
}

if (import.meta.main) {
	const distDirectory = resolve(import.meta.dir, '../dist');
	const artifacts = readdirSync(distDirectory, { withFileTypes: true })
		.filter((entry) => entry.isFile() && entry.name.endsWith('.js'))
		.map((entry) => ({
			path: `dist/${entry.name}`,
			contents: readFileSync(join(distDirectory, entry.name), 'utf8')
		}));
	const problems = findNumpyTsDuplication(artifacts);
	const sourceEntry: SourceBundleEntry = await import('../index');
	const bundledEntry: BundleEntry = await import('../dist/index.js');
	problems.push(...compareBundledPredictions(sourceEntry, bundledEntry));
	if (problems.length)
		throw new Error(`Bundled numpy-ts verification failed:\n- ${problems.join('\n- ')}`);
	console.info(
		`Verified one numpy-ts copy in ${artifacts.length} dist artifacts and source-equal predictions from dist/index.js.`
	);
}
