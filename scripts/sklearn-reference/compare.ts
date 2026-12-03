import type { ClassificationLabel, NumericTensor } from '../../src/types';
import inventory from '../../specification/public-api/model-specifications/index.json';
import type { ReferenceKind } from './extended-cases';

export const EXPECTED_SKLEARN_VERSION = '1.9.1';

export interface ReferenceCaseOutput {
	readonly model_id: 'linear-regression';
	readonly case_id: string;
	readonly coefficients: readonly number[];
	readonly intercept: number;
	readonly predictions: readonly number[];
	readonly residuals: readonly number[];
}

export interface ClassifierOutput {
	readonly classes: readonly ClassificationLabel[];
	readonly predictions: readonly ClassificationLabel[];
	readonly probabilities?: readonly (readonly number[])[];
	readonly margins?: readonly number[];
	/** Fitted `K x p` coefficients in `classes` order; present only for parameter comparisons. */
	readonly coefficients?: readonly (readonly number[])[];
	/** Fitted per-class intercepts in `classes` order; present only for parameter comparisons. */
	readonly intercepts?: readonly number[];
}

export interface ClassifierReference extends ClassifierOutput {
	readonly model_id: string;
	readonly case_id: string;
	readonly n_leaves?: number;
	readonly pruning_path?: TreeReferencePath;
}

export interface TreeReferencePath {
	readonly ccp_alphas: readonly number[];
	readonly impurities: readonly number[];
}

export interface CaseIdentity {
	readonly model_id: string;
	readonly case_id: string;
	readonly reference_kind?: ReferenceKind;
}

export interface ExtendedReference {
	readonly model_id: string;
	readonly case_id: string;
	readonly reference_kind: Exclude<ReferenceKind, 'ols' | 'classifier'>;
	readonly predictions: number[];
	readonly residuals?: number[];
	readonly coefficients?: number[];
	readonly intercept?: number;
	readonly labels?: number[];
	readonly inertia?: number;
	readonly explained_variance?: number[];
	readonly explained_variance_ratio?: number[];
	readonly singular_values?: number[];
	readonly reconstruction?: number[];
	readonly projector?: number[];
	readonly n_leaves?: number;
	readonly pruning_path?: TreeReferencePath;
}

export interface ReferenceOutput {
	readonly sklearn_version: string;
	readonly cases: readonly (ReferenceCaseOutput | ClassifierReference | ExtendedReference)[];
}

export interface NumericComparison {
	readonly passed: boolean;
	readonly maxAbsoluteError: number;
	readonly maxThresholdRatio: number;
	readonly atol: number;
	readonly rtol: number;
	readonly valueCount: number;
}

/**
 * Parse and validate the JSON response emitted by the Python reference helper.
 *
 * @param source - Raw stdout captured from the reference helper.
 * @param expected - Selected model and case identities.
 * @returns A finite, version-matched reference result.
 * @throws {Error} If the response is malformed, contains a helper error, or uses another version.
 * @example
 * ```ts
 * const reference = parseReferenceOutput(await child.stdout.text(), selectedCases);
 * ```
 */
export function parseReferenceOutput(
	source: string,
	expected: readonly CaseIdentity[]
): ReferenceOutput {
	let value: unknown;
	try {
		value = JSON.parse(source);
	} catch (error) {
		throw new Error(
			`Malformed scikit-learn reference output (invalid JSON): ${error instanceof Error ? error.message : String(error)}`
		);
	}
	if (!isRecord(value))
		throw new Error('Malformed scikit-learn reference output: expected an object.');
	if (isRecord(value.error)) {
		const code = typeof value.error.code === 'string' ? value.error.code : 'unknown-error';
		const message =
			typeof value.error.message === 'string'
				? value.error.message
				: 'Reference helper failed.';
		throw new Error(`Scikit-learn reference failed (${code}): ${message}`);
	}
	if (typeof value.sklearn_version !== 'string')
		throw new Error('Malformed scikit-learn reference output: missing sklearn_version.');
	if (value.sklearn_version !== EXPECTED_SKLEARN_VERSION)
		throw new Error(
			`Scikit-learn version mismatch: expected ${EXPECTED_SKLEARN_VERSION}, found ${value.sklearn_version}.`
		);
	if (!Array.isArray(value.cases))
		throw new Error('Malformed scikit-learn reference output: cases must be an array.');

	const pending = new Set(expected.map((item) => JSON.stringify([item.model_id, item.case_id])));
	const kinds = new Map(
		expected.map((item) => [JSON.stringify([item.model_id, item.case_id]), item.reference_kind])
	);
	if (pending.size !== expected.length) throw new Error('Duplicate benchmark case in registry.');
	const cases = value.cases.map(
		(candidate, index): ReferenceCaseOutput | ClassifierReference | ExtendedReference => {
			if (!isRecord(candidate))
				throw new Error(
					`Malformed scikit-learn reference output: case ${index} must be an object.`
				);
			if (typeof candidate.case_id !== 'string')
				throw new Error(
					`Malformed scikit-learn reference output: case ${index} has no case_id.`
				);
			const identity = JSON.stringify([candidate.model_id, candidate.case_id]);
			if (typeof candidate.model_id !== 'string' || !pending.delete(identity))
				throw new Error(`Unexpected or duplicate reference case ${identity}.`);
			const kind = kinds.get(identity);
			const nLeaves = candidate.n_leaves;
			if (
				nLeaves !== undefined &&
				(!Number.isSafeInteger(nLeaves) || (nLeaves as number) < 1)
			)
				throw new Error(`Invalid n_leaves for ${identity}.`);
			let pruningPath: TreeReferencePath | undefined;
			if (candidate.pruning_path !== undefined) {
				if (!isRecord(candidate.pruning_path))
					throw new Error(`Invalid pruning_path for ${identity}.`);
				const ccp_alphas = readFiniteArray(
					candidate.pruning_path.ccp_alphas,
					`${identity} ccp_alphas`
				);
				const impurities = readFiniteArray(
					candidate.pruning_path.impurities,
					`${identity} impurities`
				);
				if (ccp_alphas.length !== impurities.length || ccp_alphas[0] !== 0)
					throw new Error(`Invalid pruning_path for ${identity}.`);
				pruningPath = { ccp_alphas, impurities };
			}
			if (kind && candidate.reference_kind !== kind)
				throw new Error(`Missing or mismatched reference_kind for ${identity}.`);
			if (kind && kind !== 'ols' && kind !== 'classifier') {
				const readOptionalArray = (key: string) =>
					candidate[key] === undefined
						? undefined
						: readFiniteArray(candidate[key], `${identity} ${key}`);
				return {
					n_leaves: nLeaves as number | undefined,
					pruning_path: pruningPath,
					model_id: candidate.model_id,
					case_id: candidate.case_id,
					reference_kind: kind,
					predictions: readFiniteArray(candidate.predictions, `${identity} predictions`),
					residuals: readOptionalArray('residuals'),
					coefficients: readOptionalArray('coefficients'),
					intercept:
						candidate.intercept === undefined
							? undefined
							: readFiniteNumber(candidate.intercept, `${identity} intercept`),
					labels: readOptionalArray('labels'),
					inertia:
						candidate.inertia === undefined
							? undefined
							: readFiniteNumber(candidate.inertia, `${identity} inertia`),
					explained_variance: readOptionalArray('explained_variance'),
					explained_variance_ratio: readOptionalArray('explained_variance_ratio'),
					singular_values: readOptionalArray('singular_values'),
					reconstruction: readOptionalArray('reconstruction'),
					projector: readOptionalArray('projector')
				};
			}
			if (candidate.model_id !== 'linear-regression') {
				const probabilities = candidate.probabilities;
				if (probabilities !== undefined && !Array.isArray(probabilities))
					throw new Error(`Invalid probability matrix for ${identity}.`);
				return {
					n_leaves: nLeaves as number | undefined,
					pruning_path: pruningPath,
					model_id: candidate.model_id,
					case_id: candidate.case_id,
					classes: readLabels(candidate.classes, identity),
					predictions: readLabels(candidate.predictions, identity),
					probabilities: probabilities?.map((row: unknown) =>
						readFiniteArray(row, identity)
					),
					margins:
						candidate.margins === undefined
							? undefined
							: readFiniteArray(candidate.margins, `${identity} margins`),
					...(candidate.coefficients === undefined
						? {}
						: {
								coefficients: readMatrix(
									candidate.coefficients,
									`${identity} coefficients`
								)
							}),
					...(candidate.intercepts === undefined
						? {}
						: {
								intercepts: readFiniteArray(
									candidate.intercepts,
									`${identity} intercepts`
								)
							})
				};
			}
			return {
				model_id: 'linear-regression',
				case_id: candidate.case_id,
				coefficients: readFiniteArray(
					candidate.coefficients,
					`case ${candidate.case_id} coefficients`
				),
				intercept: readFiniteNumber(
					candidate.intercept,
					`case ${candidate.case_id} intercept`
				),
				predictions: readFiniteArray(
					candidate.predictions,
					`case ${candidate.case_id} predictions`
				),
				residuals: readFiniteArray(
					candidate.residuals,
					`case ${candidate.case_id} residuals`
				)
			};
		}
	);

	if (pending.size) throw new Error(`Missing reference cases: ${[...pending].join(', ')}.`);
	return {
		sklearn_version: value.sklearn_version,
		cases
	};
}

export function compareTreeInspection(
	reference: { n_leaves?: number; pruning_path?: TreeReferencePath },
	observed: { nLeaves: number; ccpAlphas: ArrayLike<number>; impurities: ArrayLike<number> },
	options: { atol: number; rtol: number; comparePath: boolean }
) {
	if (reference.n_leaves === undefined) throw new Error('Missing tree leaf count.');
	const leaves = {
		passed: reference.n_leaves === observed.nLeaves,
		expected: reference.n_leaves,
		actual: observed.nLeaves
	};
	if (!options.comparePath) return { passed: leaves.passed, leaves };
	if (!reference.pruning_path) throw new Error('Missing tree pruning path.');
	const alphas = compareNumericArrays(
		Array.from(observed.ccpAlphas),
		reference.pruning_path.ccp_alphas,
		options.atol,
		options.rtol
	);
	const impurities = compareNumericArrays(
		Array.from(observed.impurities),
		reference.pruning_path.impurities,
		options.atol,
		options.rtol
	);
	return {
		passed: leaves.passed && alphas.passed && impurities.passed,
		leaves,
		alphas,
		impurities
	};
}

export function checkFullCatalogueCoverage(ids: readonly string[]): void {
	const expected = inventory.models.map((model) => model.id);
	const got = new Set(ids);
	if (expected.some((id) => !got.has(id)) || [...got].some((id) => !expected.includes(id)))
		throw new Error('Differential cases do not cover the full model catalogue');
}
export function compareRegressor(
	actual: readonly number[],
	reference: readonly number[],
	expectedLength: number,
	atol: number,
	rtol: number
): NumericComparison {
	if (actual.length !== expectedLength || reference.length !== expectedLength)
		return {
			passed: false,
			maxAbsoluteError: Infinity,
			maxThresholdRatio: Infinity,
			atol,
			rtol,
			valueCount: Math.max(actual.length, reference.length, expectedLength)
		};
	return compareNumericArrays(actual, reference, atol, rtol);
}
export function compareKMeans(
	actual: { labels: readonly number[]; predictions: readonly number[]; inertia: number },
	reference: { labels: readonly number[]; predictions: readonly number[]; inertia: number },
	atol: number,
	rtol: number
): { passed: boolean; inertia: NumericComparison; partition: boolean } {
	const inertia = compareNumericArrays([actual.inertia], [reference.inertia], atol, rtol);
	const forward = new Map<number, number>(),
		reverse = new Map<number, number>();
	let partition =
		actual.labels.length === reference.labels.length &&
		actual.predictions.length === reference.predictions.length &&
		actual.labels.length > 0;
	for (let i = 0; partition && i < actual.labels.length; i++) {
		const a = actual.labels[i]!,
			b = reference.labels[i]!;
		if (
			!Number.isInteger(a) ||
			!Number.isInteger(b) ||
			(forward.has(a) && forward.get(a) !== b) ||
			(reverse.has(b) && reverse.get(b) !== a)
		)
			partition = false;
		else {
			forward.set(a, b);
			reverse.set(b, a);
		}
	}
	for (let i = 0; partition && i < actual.predictions.length; i++)
		if (forward.get(actual.predictions[i]!) !== reference.predictions[i]) partition = false;
	return { passed: partition && inertia.passed, inertia, partition };
}
export function comparePca(
	actual: {
		explained_variance: readonly number[];
		explained_variance_ratio: readonly number[];
		singular_values: readonly number[];
		reconstruction: readonly number[];
		projector: readonly number[];
	},
	reference: typeof actual,
	atol: number,
	rtol: number
): Record<string, NumericComparison> {
	return Object.fromEntries(
		(
			[
				'explained_variance',
				'explained_variance_ratio',
				'singular_values',
				'reconstruction',
				'projector'
			] as const
		).map((key) => [key, compareNumericArrays(actual[key], reference[key], atol, rtol)])
	);
}
export function pcaProjector(
	components: ArrayLike<number>,
	count: number,
	width: number
): Float64Array {
	if (
		!Number.isSafeInteger(count) ||
		!Number.isSafeInteger(width) ||
		count < 1 ||
		width < 1 ||
		components.length !== count * width
	)
		throw new Error('Invalid PCA component shape');
	const projector = new Float64Array(width * width);
	for (let i = 0; i < width; i++)
		for (let j = 0; j < width; j++)
			for (let k = 0; k < count; k++) {
				const value = components[k * width + i]! * components[k * width + j]!;
				if (!Number.isFinite(value)) throw new Error('Non-finite PCA components');
				projector[i * width + j]! += value;
			}
	return projector;
}

/**
 * Compare same-shaped numeric outputs with a scale-aware absolute-relative threshold.
 *
 * @param actual - Values produced by web-ml.
 * @param reference - Values produced by scikit-learn.
 * @param atol - Absolute tolerance for values near zero.
 * @param rtol - Relative tolerance scaled by the reference magnitude.
 * @returns Maximum absolute error, maximum threshold ratio, and pass status.
 * @throws {Error} If either tolerance is negative or non-finite.
 * @example
 * ```ts
 * const result = compareNumericArrays(actual, reference, 1e-9, 1e-9);
 * ```
 */
export function compareNumericArrays(
	actual: readonly number[],
	reference: readonly number[],
	atol: number,
	rtol: number
): NumericComparison {
	if (!Number.isFinite(atol) || atol < 0 || !Number.isFinite(rtol) || rtol < 0)
		throw new Error('Comparison tolerances must be non-negative finite numbers.');
	if (actual.length !== reference.length)
		return {
			passed: false,
			maxAbsoluteError: Number.POSITIVE_INFINITY,
			maxThresholdRatio: Number.POSITIVE_INFINITY,
			atol,
			rtol,
			valueCount: Math.max(actual.length, reference.length)
		};

	let maxAbsoluteError = 0;
	let maxThresholdRatio = 0;
	let passed = true;
	for (let index = 0; index < actual.length; index += 1) {
		const actualValue = actual[index]!;
		const referenceValue = reference[index]!;
		if (!Number.isFinite(actualValue) || !Number.isFinite(referenceValue)) {
			passed = false;
			maxAbsoluteError = Number.POSITIVE_INFINITY;
			maxThresholdRatio = Number.POSITIVE_INFINITY;
			continue;
		}
		const error = Math.abs(actualValue - referenceValue);
		const threshold = atol + rtol * Math.abs(referenceValue);
		const ratio =
			threshold === 0 ? (error === 0 ? 0 : Number.POSITIVE_INFINITY) : error / threshold;
		maxAbsoluteError = Math.max(maxAbsoluteError, error);
		maxThresholdRatio = Math.max(maxThresholdRatio, ratio);
		if (error > threshold) passed = false;
	}

	return { passed, maxAbsoluteError, maxThresholdRatio, atol, rtol, valueCount: actual.length };
}

function readFiniteArray(value: unknown, label: string): number[] {
	if (
		!Array.isArray(value) ||
		!value.every((item) => typeof item === 'number' && Number.isFinite(item))
	)
		throw new Error(
			`Malformed scikit-learn reference output: ${label} must be a finite numeric array.`
		);
	return value;
}

function readMatrix(value: unknown, label: string): number[][] {
	if (!Array.isArray(value))
		throw new Error(
			`Malformed scikit-learn reference output: ${label} must be a numeric matrix.`
		);
	return value.map((row) => readFiniteArray(row, label));
}

function readFiniteNumber(value: unknown, label: string): number {
	if (typeof value !== 'number' || !Number.isFinite(value))
		throw new Error(`Malformed scikit-learn reference output: ${label} must be finite.`);
	return value;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function readLabels(value: unknown, context: string): ClassificationLabel[] {
	if (
		!Array.isArray(value) ||
		!value.every(
			(label) =>
				typeof label === 'boolean' || typeof label === 'string' || Number.isFinite(label)
		)
	)
		throw new Error(`Invalid class labels for ${context}.`);
	return value;
}

/** Check exact label identity, then compare probabilities in reference class order. */
export function compareClassifier(
	actual: ClassifierOutput,
	reference: ClassifierOutput,
	trainingLabels: readonly ClassificationLabel[],
	rowCount: number,
	tolerance: number | null
) {
	const expected = new Set(trainingLabels);
	for (const output of [actual, reference]) {
		if (
			output.classes.length !== expected.size ||
			new Set(output.classes).size !== expected.size ||
			output.classes.some((label) => !expected.has(label))
		)
			throw new Error('Class axis differs from the training label set.');
		if (
			output.predictions.length !== rowCount ||
			output.predictions.some((label) => !expected.has(label))
		)
			throw new Error('Invalid held-out prediction count or class label.');
	}
	if (new Set(reference.predictions).size < 2)
		throw new Error('Reference holdout predicts fewer than two classes.');
	const mismatches = actual.predictions.flatMap((label, row) =>
		label === reference.predictions[row]
			? []
			: [{ row, actual: label, expected: reference.predictions[row] }]
	);
	const labels = { passed: mismatches.length === 0, valueCount: rowCount, mismatches };
	if (tolerance === null) return { labels };
	const columns = reference.classes.map((label) => actual.classes.indexOf(label));
	function probabilityRows(output: ClassifierOutput) {
		const rows = output.probabilities;
		if (!rows || rows.length !== rowCount || rows.some((row) => row.length !== expected.size))
			throw new Error(
				`Expected probability matrix with shape [${rowCount}, ${expected.size}].`
			);
		return rows;
	}
	const ordered = probabilityRows(actual).flatMap((row) => columns.map((column) => row[column]!));
	const probabilities = compareNumericArrays(
		ordered,
		probabilityRows(reference).flat(),
		tolerance,
		tolerance
	);
	return { labels, probabilities };
}

/** Extract one native binary decision value per holdout before aligning its sign. */
export function readBinaryMarginTensor(
	tensor: Pick<NumericTensor, 'ndim' | 'shape' | 'get'>,
	rowCount: number
): number[] {
	if (
		tensor.ndim !== 2 ||
		tensor.shape.length !== 2 ||
		tensor.shape[0] !== rowCount ||
		tensor.shape[1] !== 1
	)
		throw new Error(
			`Expected worker margin tensor with shape [${rowCount}, 1], received [${tensor.shape}].`
		);
	return Array.from({ length: rowCount }, (_, row) => Number(tensor.get([row, 0])));
}

/** Both arrays are raw. LIBSVM votes for its first class on positive scores, sklearn for its second. */
export function compareBinaryMargins(
	actual: ClassifierOutput,
	reference: ClassifierOutput,
	rowCount: number,
	positiveLabel: ClassificationLabel,
	tolerance: number
) {
	if (!Number.isFinite(tolerance) || tolerance <= 0)
		throw new Error('A positive finite margin tolerance is required.');
	function aligned(output: ClassifierOutput, nativePositiveIndex: 0 | 1) {
		if (
			output.classes.length !== 2 ||
			new Set(output.classes).size !== 2 ||
			!output.classes.includes(positiveLabel)
		)
			throw new Error(
				'Binary margin class axis must contain two distinct labels including the positive label.'
			);
		if (!output.margins || output.margins.length !== rowCount)
			throw new Error(`Expected a decision margin for each of ${rowCount} holdouts.`);
		const sign = output.classes[nativePositiveIndex] === positiveLabel ? 1 : -1;
		return output.margins.map((value) => sign * value);
	}
	return compareNumericArrays(aligned(actual, 0), aligned(reference, 1), tolerance, tolerance);
}

/** Fitted multiclass parameters with one coefficient row and one intercept per class. */
export interface ClassifierParameters {
	readonly classes: readonly ClassificationLabel[];
	readonly coefficients: readonly (readonly number[])[];
	readonly intercepts: readonly number[];
}

/** Tolerances and checks for {@link compareClassifierParameters}. */
export interface ParameterComparisonOptions {
	readonly tolerance: number;
	readonly centreCoefficients: boolean;
	readonly zeroPatternThreshold?: number;
}

/**
 * Apply the canonical form of a multinomial fit to reference parameters.
 *
 * Intercepts are always centred across classes; coefficient columns are centred only when
 * `centreCoefficients` is true.
 *
 * @param parameters - Reference coefficients and intercepts with one row per class.
 * @param centreCoefficients - Whether to centre each coefficient column across classes.
 * @returns Centred copies; the input is not modified.
 * @throws {Error} If the matrix shape is inconsistent.
 * @example
 * ```ts
 * centreClassifierParameters({ coefficients: [[1], [3]], intercepts: [0, 2] }, true);
 * ```
 */
export function centreClassifierParameters(
	parameters: Pick<ClassifierParameters, 'coefficients' | 'intercepts'>,
	centreCoefficients: boolean
): { coefficients: number[][]; intercepts: number[] } {
	const classCount = parameters.intercepts.length;
	if (classCount === 0 || parameters.coefficients.length !== classCount)
		throw new Error('Parameter rows must match the number of classes.');
	const width = parameters.coefficients[0]!.length;
	if (parameters.coefficients.some((row) => row.length !== width))
		throw new Error('Coefficient rows must have equal length.');
	const meanIntercept = parameters.intercepts.reduce((sum, value) => sum + value, 0) / classCount;
	const intercepts = parameters.intercepts.map((value) => value - meanIntercept);
	const coefficients = parameters.coefficients.map((row) => [...row]);
	if (centreCoefficients)
		for (let column = 0; column < width; column += 1) {
			let total = 0;
			for (const row of coefficients) total += row[column]!;
			const mean = total / classCount;
			for (const row of coefficients) row[column] = row[column]! - mean;
		}
	return { coefficients, intercepts };
}

/**
 * Compare worker parameters with a centred reference in the reference class order.
 *
 * @param actual - Worker parameters in the worker's class order.
 * @param reference - Scikit-learn parameters in its class order.
 * @param options - Tolerance, centring and optional zero-pattern threshold.
 * @returns Coefficient and intercept comparisons, plus the zero-pattern check when requested.
 * @throws {Error} If the class axes or matrix shapes differ.
 * @example
 * ```ts
 * compareClassifierParameters(worker, reference, { tolerance: 1e-5, centreCoefficients: true });
 * ```
 */
export function compareClassifierParameters(
	actual: ClassifierParameters,
	reference: ClassifierParameters,
	options: ParameterComparisonOptions
) {
	if (
		actual.classes.length !== reference.classes.length ||
		reference.classes.some((label) => !actual.classes.includes(label))
	)
		throw new Error('Parameter class axis differs from the reference.');
	const order = reference.classes.map((label) => actual.classes.indexOf(label));
	const ordered = {
		coefficients: order.map((index) => actual.coefficients[index]!),
		intercepts: order.map((index) => actual.intercepts[index]!)
	};
	const centred = centreClassifierParameters(reference, options.centreCoefficients);
	const coefficients = compareNumericArrays(
		ordered.coefficients.flat(),
		centred.coefficients.flat(),
		options.tolerance,
		options.tolerance
	);
	const intercepts = compareNumericArrays(
		ordered.intercepts,
		centred.intercepts,
		options.tolerance,
		options.tolerance
	);
	let zeroPattern:
		| {
				passed: boolean;
				mismatches: {
					class: ClassificationLabel;
					column: number;
					actual: number;
					reference: number;
				}[];
		  }
		| undefined;
	if (options.zeroPatternThreshold !== undefined) {
		const threshold = options.zeroPatternThreshold;
		const mismatches: NonNullable<typeof zeroPattern>['mismatches'] = [];
		reference.classes.forEach((label, row) =>
			centred.coefficients[row]!.forEach((expected, column) => {
				const observed = ordered.coefficients[row]![column]!;
				// A reference coefficient above the threshold must be non-zero in the worker fit,
				// and every exact worker zero must have a reference magnitude within the threshold.
				if (observed === 0 && Math.abs(expected) > threshold)
					mismatches.push({
						class: label,
						column,
						actual: observed,
						reference: expected
					});
			})
		);
		zeroPattern = { passed: mismatches.length === 0, mismatches };
	}
	return {
		passed: coefficients.passed && intercepts.passed && (zeroPattern?.passed ?? true),
		coefficients,
		intercepts,
		zeroPattern
	};
}
