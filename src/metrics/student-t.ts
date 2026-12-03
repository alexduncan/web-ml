/** Guard for continued-fraction denominators, as in Numerical Recipes §6.4. */
const TINY = 1e-300;

/** Convergence tolerance of the continued fraction. */
const CONTINUED_FRACTION_EPSILON = 1e-16;

/** Degrees of freedom from which `1 / B(ν/2, ½)` uses the asymptotic series. */
const ASYMPTOTIC_THRESHOLD = 64;

/** Coefficients `c₀ … c₇` of the expansion of `Γ(a + ½) / (Γ(a) √a)` in powers of `1/a`. */
const GAMMA_RATIO_COEFFICIENTS = [
	1,
	-1 / 8,
	1 / 128,
	5 / 1024,
	-21 / 32768,
	-399 / 262144,
	869 / 4194304,
	39325 / 33554432
] as const;

function guard(value: number): number {
	return Math.abs(value) < TINY ? TINY : value;
}

/**
 * Evaluates `1 / B(a, ½) = Γ(a + ½) / (Γ(a) √π)` for `a = ν / 2`.
 *
 * For `ν < 64` an exact-ratio recurrence is used (at most 31 steps). For `ν ≥ 64` the
 * asymptotic expansion DLMF 5.11.13 of `Γ(a + ½) / Γ(a)` is used, so the cost is O(1).
 */
function inverseBeta(degreesOfFreedom: number): number {
	const a = degreesOfFreedom / 2;
	if (degreesOfFreedom >= ASYMPTOTIC_THRESHOLD) {
		const z = 1 / a;
		let series: number = GAMMA_RATIO_COEFFICIENTS[7];
		for (let k = 6; k >= 0; k--) {
			series = series * z + (GAMMA_RATIO_COEFFICIENTS[k] ?? 0);
		}
		return Math.sqrt(a / Math.PI) * series;
	}
	let current: number;
	let value: number;
	if (degreesOfFreedom % 2 === 1) {
		current = 0.5;
		value = 1 / Math.PI;
	} else {
		current = 1;
		value = 0.5;
	}
	while (current < a) {
		value = (value * (current + 0.5)) / current;
		current += 1;
	}
	return value;
}

/**
 * Modified Lentz evaluation of the incomplete-beta continued fraction
 * (Press et al., _Numerical Recipes_, 3rd ed., §6.4, `betacf`).
 *
 * @returns The fraction, or `NaN` when it does not converge within the iteration cap.
 */
function continuedFraction(p: number, r: number, z: number, maxIterations: number): number {
	let c = 1;
	let d = 1 / guard(1 - ((p + r) * z) / (p + 1));
	let h = d;
	for (let m = 1; m <= maxIterations; m++) {
		const even = (m * (r - m) * z) / ((p - 1 + 2 * m) * (p + 2 * m));
		d = 1 / guard(1 + even * d);
		c = guard(1 + even / c);
		h = h * d * c;
		const odd = (-(p + m) * (p + r + m) * z) / ((p + 2 * m) * (p + 1 + 2 * m));
		d = 1 / guard(1 + odd * d);
		c = guard(1 + odd / c);
		const delta = d * c;
		h = h * delta;
		if (Math.abs(delta - 1) <= CONTINUED_FRACTION_EPSILON) {
			return h;
		}
	}
	return Number.NaN;
}

/**
 * Lower tail `F(−u; ν) = ½ · I_x(ν/2, ½)` with `x = ν / (ν + u²)`, for finite `u > 0`.
 *
 * `x` and `1 − x` are formed without overflow or cancellation, and the logarithms use
 * `log1p` so that `a · ln x` stays accurate when `x` is near 1 and `a` is large.
 */
function lowerTail(u: number, degreesOfFreedom: number): number {
	const a = degreesOfFreedom / 2;
	const b = 0.5;
	let x: number;
	let y: number;
	let lnX: number;
	let lnY: number;
	if (u <= Math.sqrt(degreesOfFreedom)) {
		const w = (u * u) / degreesOfFreedom;
		const log = Math.log1p(w);
		x = 1 / (1 + w);
		y = w / (1 + w);
		lnX = -log;
		lnY = Math.log(w) - log;
	} else {
		const r = Math.sqrt(degreesOfFreedom) / u;
		const r2 = r * r;
		const log = Math.log1p(r2);
		x = r2 / (1 + r2);
		y = 1 / (1 + r2);
		lnX = 2 * Math.log(r) - log;
		lnY = -log;
	}
	const front = Math.exp(a * lnX + b * lnY) * inverseBeta(degreesOfFreedom);
	const maxIterations = 64 + Math.ceil(8 * Math.sqrt(a));
	let incomplete: number;
	if (x < (a + 1) / (a + b + 2)) {
		incomplete = (front * continuedFraction(a, b, x, maxIterations)) / a;
	} else {
		incomplete = 1 - (front * continuedFraction(b, a, y, maxIterations)) / b;
	}
	if (Number.isNaN(incomplete)) {
		return Number.NaN;
	}
	return Math.min(0.5, Math.max(0, incomplete / 2));
}

/**
 * Cumulative distribution function of Student's t distribution.
 *
 * Uses symmetry around zero. The lower tail `q = F(−|t|) = ½ · I_x(ν/2, ½)` with
 * `x = ν / (ν + t²)` is evaluated directly through the regularised incomplete beta function
 * (modified Lentz continued fraction, Press et al., _Numerical Recipes_ §6.4), and
 * `F(t) = q` for `t < 0`, `1 − q` for `t > 0`. No small probability is formed as
 * `½ + (a number near −½)`. `1 / B(ν/2, ½)` comes from an exact-ratio recurrence for
 * `ν < 64` and from the asymptotic expansion DLMF 5.11.13 for `ν ≥ 64`.
 *
 * Accuracy by degrees of freedom `ν`: for `ν ≤ 1000`, 1e-14 absolute and 3e-13 relative in the
 * lower tail; for `ν ≤ 10^4`, 1e-13 and 2e-12; for `ν ≤ 10^6`, 1e-11 and 2e-10; beyond that
 * accuracy degrades with `ν`.
 *
 * @param t - Evaluation point; `±Infinity` and `NaN` are handled.
 * @param degreesOfFreedom - Positive safe integer `ν`; the caller guarantees the precondition
 * and it is not validated here.
 * @returns `P(T ≤ t)`, or `NaN` when `t` is `NaN` or the continued fraction does not converge.
 * @throws Never throws.
 * @example
 * studentTCdf(1, 1); // 0.75
 * @internal
 */
export function studentTCdf(t: number, degreesOfFreedom: number): number {
	if (Number.isNaN(t)) {
		return Number.NaN;
	}
	if (t === Number.POSITIVE_INFINITY) {
		return 1;
	}
	if (t === Number.NEGATIVE_INFINITY) {
		return 0;
	}
	if (t === 0) {
		return 0.5;
	}
	const q = lowerTail(Math.abs(t), degreesOfFreedom);
	return t < 0 ? q : 1 - q;
}
