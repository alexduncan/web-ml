import { TrainingError } from '../training/errors';
import { studentTCdf } from './student-t';

/** Options for {@link bayesianCorrelatedTTest}. */
export interface BayesianCorrelatedTTestOptions {
	/** Half-width of the region of practical equivalence, in score units. Finite and >= 0. */
	readonly rope: number;
	/** Test-set share of each partition, n_test / (n_train + n_test). Finite, in (0, 1). */
	readonly testFraction: number;
}

/** Posterior probabilities of {@link bayesianCorrelatedTTest}, stated on `δ = A − B`. */
export interface BayesianCorrelatedTTestResult {
	/** P(δ < −rope): A's expected score is lower than B's by more than rope. */
	readonly probabilityLower: number;
	/** P(−rope ≤ δ ≤ rope). Exactly 0 when rope is 0 and the scale is positive. */
	readonly probabilityEquivalent: number;
	/** P(δ > rope): A's expected score is higher than B's by more than rope. */
	readonly probabilityHigher: number;
	/** Posterior location: the mean of the paired differences A[i] − B[i]. */
	readonly meanDifference: number;
	/** Posterior scale; 0 for a point-mass posterior. */
	readonly scale: number;
	/** n − 1. */
	readonly degreesOfFreedom: number;
}

/** Alternative hypothesis about `mean(A − B)` relative to 0. */
export type TTestAlternative = 'two-sided' | 'less' | 'greater';

/** Options for {@link correctedResampledTTest}. */
export interface CorrectedResampledTTestOptions {
	/** Test-set share of each partition, n_test / (n_train + n_test). Finite, in (0, 1). */
	readonly testFraction: number;
	/** Alternative hypothesis about mean(A − B) relative to 0. Defaults to 'two-sided'. */
	readonly alternative?: TTestAlternative;
}

/** Result of {@link correctedResampledTTest}. */
export interface CorrectedResampledTTestResult {
	/** meanDifference / standardError; ±Infinity or 0 in the zero-variance case. */
	readonly statistic: number;
	/** p-value for the requested alternative. */
	readonly pValue: number;
	/** n − 1. */
	readonly degreesOfFreedom: number;
	/** Mean of the paired differences A[i] − B[i]. */
	readonly meanDifference: number;
	/** sqrt((1/n + testFraction/(1 − testFraction)) · s²); 0 in the zero-variance case. */
	readonly standardError: number;
	/** The alternative that was tested. */
	readonly alternative: TTestAlternative;
}

interface ComparisonSummary {
	readonly meanDifference: number;
	/** Posterior scale and corrected standard error; 0 when degenerate. */
	readonly scale: number;
	readonly degreesOfFreedom: number;
	readonly degenerate: boolean;
}

function invalid(message: string): TrainingError {
	return new TrainingError('invalid-request', message);
}

function isObject(value: unknown): value is object {
	return typeof value === 'object' && value !== null;
}

function readLength(name: string, value: unknown): number {
	if (!isObject(value)) {
		throw invalid(`${name} must be an array-like object of numbers.`);
	}
	const length = (value as { readonly length?: unknown }).length;
	if (typeof length !== 'number' || !Number.isSafeInteger(length) || length < 0) {
		throw invalid(`${name} must have a non-negative integer length.`);
	}
	return length;
}

function validateTestFraction(testFraction: unknown): number {
	if (
		typeof testFraction !== 'number' ||
		!Number.isFinite(testFraction) ||
		!(testFraction > 0) ||
		!(testFraction < 1)
	) {
		throw invalid('testFraction must be a finite number greater than 0 and less than 1.');
	}
	return testFraction;
}

function checkedCdf(value: number): number {
	if (Number.isNaN(value)) {
		throw new TrainingError(
			'numerical-failure',
			'The Student-t cumulative distribution function did not converge.'
		);
	}
	return value;
}

/**
 * Validates shared input in the documented order and summarises the paired differences.
 * `validateOptions` runs after the length checks and before the per-value checks.
 */
function summarise(
	scoresA: ArrayLike<number>,
	scoresB: ArrayLike<number>,
	options: unknown,
	validateOptions: (options: object) => number
): ComparisonSummary {
	if (!isObject(options)) {
		throw invalid('options must be an object.');
	}
	const lengthA = readLength('scoresA', scoresA);
	const lengthB = readLength('scoresB', scoresB);
	if (lengthA !== lengthB) {
		throw invalid(
			`scoresA and scoresB must have the same length (received ${lengthA} and ${lengthB}).`
		);
	}
	const n = lengthA;
	if (n < 2) {
		throw invalid('scoresA and scoresB must each contain at least 2 scores.');
	}
	const testFraction = validateOptions(options);
	const differences = new Float64Array(n);
	for (let i = 0; i < n; i++) {
		const a: unknown = scoresA[i];
		if (typeof a !== 'number' || !Number.isFinite(a)) {
			throw invalid(`scoresA[${i}] must be a finite number.`);
		}
		const b: unknown = scoresB[i];
		if (typeof b !== 'number' || !Number.isFinite(b)) {
			throw invalid(`scoresB[${i}] must be a finite number.`);
		}
		differences[i] = a - b;
	}
	for (let i = 0; i < n; i++) {
		if (!Number.isFinite(differences[i])) {
			throw invalid(`The difference scoresA[${i}] - scoresB[${i}] is not finite.`);
		}
	}
	const first = differences[0] as number;
	let identical = true;
	for (let i = 1; i < n; i++) {
		if (differences[i] !== first) {
			identical = false;
			break;
		}
	}
	const degreesOfFreedom = n - 1;
	if (identical) {
		return { meanDifference: first, scale: 0, degreesOfFreedom, degenerate: true };
	}
	let sum = 0;
	for (let i = 0; i < n; i++) {
		sum += differences[i] as number;
	}
	const meanDifference = sum / n;
	let squares = 0;
	for (let i = 0; i < n; i++) {
		const deviation = (differences[i] as number) - meanDifference;
		squares += deviation * deviation;
	}
	const variance = squares / (n - 1);
	const scale = Math.sqrt((1 / n + testFraction / (1 - testFraction)) * variance);
	if (!Number.isFinite(scale)) {
		throw new TrainingError(
			'numerical-failure',
			'The corrected variance of the paired differences overflowed.'
		);
	}
	if (scale === 0) {
		return { meanDifference, scale: 0, degreesOfFreedom, degenerate: true };
	}
	return { meanDifference, scale, degreesOfFreedom, degenerate: false };
}

/**
 * Bayesian correlated t-test for the difference between two models' cross-validated scores
 * (Corani & Benavoli, 2015).
 *
 * With paired differences `d[i] = A[i] − B[i]`, `n` partitions, mean `d̄`, sample variance
 * `s² = Σ (d[i] − d̄)² / (n − 1)` and correlation `ρ = testFraction`, the posterior of the
 * expected difference `δ` is Student-t with `n − 1` degrees of freedom, location `d̄` and
 * scale `σ = sqrt((1/n + ρ/(1 − ρ)) · s²)`. The probabilities are
 * `P(δ < −rope) = F((−rope − d̄)/σ)`, `P(δ > rope) = F((d̄ − rope)/σ)` and
 * `P(−rope ≤ δ ≤ rope) = max(0, 1 − (P(δ < −rope) + P(δ > rope)))`, where `F` is the Student-t
 * cumulative distribution function. When every difference is identical the posterior is a
 * point mass at `d̄` and the closed interval `[−rope, rope]` is the equivalence region.
 *
 * Results are stated on `δ = A − B`: for scores where higher is better `probabilityHigher`
 * means A is better, and for losses it means A is worse. Scores may be in any consistent unit.
 *
 * @param scoresA - Per-partition scores of model A.
 * @param scoresB - Per-partition scores of model B, paired with `scoresA` by index.
 * @param options - Region of practical equivalence and test-set share of each partition.
 * @returns The posterior probabilities with the posterior location, scale and degrees of freedom.
 * @throws {TrainingError} With code `invalid-request` for invalid input, and with code
 * `numerical-failure` when the corrected variance overflows or the Student-t evaluation does
 * not converge.
 * @example
 * ```ts
 * const a = [0.82, 0.79, 0.85, 0.81, 0.84, 0.8, 0.83, 0.86, 0.78, 0.82];
 * const b = [0.8, 0.78, 0.81, 0.8, 0.82, 0.79, 0.8, 0.83, 0.79, 0.8];
 * const result = bayesianCorrelatedTTest(a, b, { rope: 0.01, testFraction: 0.1 });
 * result.probabilityHigher; // about 0.8777
 * ```
 */
export function bayesianCorrelatedTTest(
	scoresA: ArrayLike<number>,
	scoresB: ArrayLike<number>,
	options: BayesianCorrelatedTTestOptions
): BayesianCorrelatedTTestResult {
	let rope = 0;
	const summary = summarise(scoresA, scoresB, options, (checked) => {
		const candidate: unknown = (checked as { readonly rope?: unknown }).rope;
		if (typeof candidate !== 'number' || !Number.isFinite(candidate) || candidate < 0) {
			throw invalid('rope must be a finite number greater than or equal to 0.');
		}
		rope = candidate;
		return validateTestFraction((checked as { readonly testFraction?: unknown }).testFraction);
	});
	const { meanDifference, scale, degreesOfFreedom } = summary;
	if (summary.degenerate) {
		return {
			probabilityLower: meanDifference < -rope ? 1 : 0,
			probabilityEquivalent: meanDifference >= -rope && meanDifference <= rope ? 1 : 0,
			probabilityHigher: meanDifference > rope ? 1 : 0,
			meanDifference,
			scale: 0,
			degreesOfFreedom
		};
	}
	const probabilityLower = checkedCdf(
		studentTCdf((-rope - meanDifference) / scale, degreesOfFreedom)
	);
	const probabilityHigher = checkedCdf(
		studentTCdf((meanDifference - rope) / scale, degreesOfFreedom)
	);
	const probabilityEquivalent =
		rope === 0 ? 0 : Math.max(0, 1 - (probabilityLower + probabilityHigher));
	return {
		probabilityLower,
		probabilityEquivalent,
		probabilityHigher,
		meanDifference,
		scale,
		degreesOfFreedom
	};
}

/**
 * Nadeau–Bengio corrected resampled t-test for the difference between two models'
 * cross-validated scores (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004).
 *
 * With paired differences `d[i] = A[i] − B[i]`, `n` partitions, mean `d̄`, sample variance
 * `s² = Σ (d[i] − d̄)² / (n − 1)` and `ρ = testFraction`, the standard error is
 * `sqrt((1/n + ρ/(1 − ρ)) · s²)` (the factor equals `1/n + n_test/n_train`), the statistic is
 * `t = d̄ / standardError` and the reference distribution is Student-t with `n − 1` degrees of
 * freedom. The p-value is `min(1, 2 · F(−|t|))` for `'two-sided'`, `F(t)` for `'less'` and
 * `F(−t)` for `'greater'`. When every difference is identical the standard error is 0 and
 * the statistic is `0`, `+Infinity` or `−Infinity` by the sign of `d̄`.
 *
 * @param scoresA - Per-partition scores of model A.
 * @param scoresB - Per-partition scores of model B, paired with `scoresA` by index.
 * @param options - Test-set share of each partition and the alternative (default `'two-sided'`).
 * @returns The statistic, p-value, degrees of freedom, mean difference and standard error.
 * @throws {TrainingError} With code `invalid-request` for invalid input, and with code
 * `numerical-failure` when the corrected variance overflows or the Student-t evaluation does
 * not converge.
 * @example
 * ```ts
 * const a = [0.82, 0.79, 0.85, 0.81, 0.84, 0.8, 0.83, 0.86, 0.78, 0.82];
 * const b = [0.8, 0.78, 0.81, 0.8, 0.82, 0.79, 0.8, 0.83, 0.79, 0.8];
 * const result = correctedResampledTTest(a, b, { testFraction: 0.1 });
 * result.pValue; // about 0.02066
 * ```
 */
export function correctedResampledTTest(
	scoresA: ArrayLike<number>,
	scoresB: ArrayLike<number>,
	options: CorrectedResampledTTestOptions
): CorrectedResampledTTestResult {
	let alternative = 'two-sided' as TTestAlternative;
	const summary = summarise(scoresA, scoresB, options, (checked) => {
		const testFraction = validateTestFraction(
			(checked as { readonly testFraction?: unknown }).testFraction
		);
		const candidate: unknown = (checked as { readonly alternative?: unknown }).alternative;
		if (candidate !== undefined) {
			if (candidate !== 'two-sided' && candidate !== 'less' && candidate !== 'greater') {
				throw invalid("alternative must be 'two-sided', 'less' or 'greater'.");
			}
			alternative = candidate;
		}
		return testFraction;
	});
	const { meanDifference, scale, degreesOfFreedom } = summary;
	let statistic: number;
	if (summary.degenerate) {
		statistic =
			meanDifference === 0
				? 0
				: meanDifference > 0
					? Number.POSITIVE_INFINITY
					: Number.NEGATIVE_INFINITY;
	} else {
		statistic = meanDifference / scale;
	}
	let pValue: number;
	if (alternative === 'two-sided') {
		pValue = Math.min(1, 2 * checkedCdf(studentTCdf(-Math.abs(statistic), degreesOfFreedom)));
	} else if (alternative === 'less') {
		pValue = checkedCdf(studentTCdf(statistic, degreesOfFreedom));
	} else {
		pValue = checkedCdf(studentTCdf(-statistic, degreesOfFreedom));
	}
	return {
		statistic,
		pValue,
		degreesOfFreedom,
		meanDifference,
		standardError: scale,
		alternative
	};
}
