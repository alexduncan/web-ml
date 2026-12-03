import { describe, expect, test } from 'bun:test';
import { studentTCdf as F } from './student-t';

function relativeError(actual: number, reference: number): number {
	return Math.abs(actual - reference) / Math.abs(reference);
}

describe('studentTCdf identities', () => {
	test('matches closed forms and reference quantiles', () => {
		expect(Math.abs(F(1, 1) - 0.75)).toBeLessThan(1e-15);
		expect(Math.abs(F(2, 2) - (0.5 + 1 / Math.sqrt(6)))).toBeLessThan(1e-15);
		const t = -3;
		const closed = 0.5 + (t * (t * t + 6)) / (2 * Math.pow(t * t + 4, 1.5));
		expect(Math.abs(F(-3, 4) - closed)).toBeLessThan(1e-15);
		expect(closed).toBeCloseTo(0.01997098403586, 12);
		expect(Math.abs(F(1.5, 7) - 0.9113507565050151)).toBeLessThan(1e-12);
		expect(Math.abs(F(12.706204736174707, 1) - 0.975)).toBeLessThan(1e-12);
		expect(Math.abs(F(2.0422724563012373, 30) - 0.975)).toBeLessThan(1e-12);
	});

	test('is exactly one half at zero', () => {
		for (const nu of [1, 2, 3, 10, 101]) {
			expect(F(0, nu)).toBe(0.5);
		}
		for (const nu of [1, 2, 9]) {
			expect(F(-0, nu)).toBe(0.5);
		}
	});

	test('is symmetric', () => {
		for (const t of [0.3, 2.1, 7.3, 40]) {
			for (const nu of [1, 2, 5, 14, 30, 101]) {
				expect(Math.abs(F(-t, nu) + F(t, nu) - 1)).toBeLessThan(1e-15);
			}
		}
	});
});

describe('studentTCdf special values', () => {
	test('handles infinities and NaN', () => {
		for (const nu of [1, 2, 9]) {
			expect(F(Number.POSITIVE_INFINITY, nu)).toBe(1);
			expect(F(Number.NEGATIVE_INFINITY, nu)).toBe(0);
			expect(Number.isNaN(F(Number.NaN, nu))).toBe(true);
		}
	});
});

describe('studentTCdf monotonicity', () => {
	function checkGrid(nu: number, points: number): void {
		let previous = -Infinity;
		for (let i = 0; i < points; i++) {
			const t = -50 + (100 * i) / (points - 1);
			const value = F(t, nu);
			expect(value).toBeGreaterThanOrEqual(0);
			expect(value).toBeLessThanOrEqual(1);
			if (value < previous) {
				throw new Error(`non-monotone at nu=${nu}, t=${t}: ${value} < ${previous}`);
			}
			previous = value;
		}
	}

	test('is non-decreasing on 200-point grids', () => {
		for (const nu of [1, 2, 3, 30, 101, 1000]) {
			checkGrid(nu, 200);
		}
	});

	test('is non-decreasing on 20 001-point grids', () => {
		for (const nu of [2, 30, 101]) {
			checkGrid(nu, 20_001);
		}
	});
});

describe('studentTCdf lower-tail accuracy', () => {
	test('matches stable closed forms for nu = 1 and nu = 2', () => {
		for (const u of [10, 1e3, 1e6]) {
			const one = Math.atan(1 / u) / Math.PI;
			expect(relativeError(F(-u, 1), one)).toBeLessThanOrEqual(1e-12);
			const w = Math.sqrt(u * u + 2);
			const two = 1 / (w * (w + u));
			expect(relativeError(F(-u, 2), two)).toBeLessThanOrEqual(1e-12);
		}
		const huge = F(-1e300, 1);
		expect(huge).toBeGreaterThan(0);
		expect(relativeError(huge, 1 / (Math.PI * 1e300))).toBeLessThanOrEqual(1e-12);
	});

	test('matches independent tail-series values', () => {
		expect(relativeError(F(-40, 30), 6.86302259720321e-28)).toBeLessThanOrEqual(1e-12);
		expect(relativeError(F(-10, 101), 4.48683262010972e-17)).toBeLessThanOrEqual(1e-12);
		expect(relativeError(F(-20, 14), 5.37670027161562e-12)).toBeLessThanOrEqual(1e-12);
	});

	test('matches high-precision values for large degrees of freedom', () => {
		expect(relativeError(F(-1.5, 100000), 6.68087797614153e-2)).toBeLessThanOrEqual(3e-14);
		expect(relativeError(F(-5, 1000), 3.383628182324315e-7)).toBeLessThanOrEqual(3e-13);
		expect(Math.abs(F(-0.5, 1000000) - 3.085375937361857e-1)).toBeLessThanOrEqual(1e-14);
		expect(relativeError(F(-1.75, 10000), 4.007449134371308e-2)).toBeLessThanOrEqual(2e-12);
		expect(relativeError(F(-2, 1000000), 2.27502669256596e-2)).toBeLessThanOrEqual(2e-10);
	});
});

describe('studentTCdf convergence', () => {
	test('is finite and within [0, 0.5] over a wide range of arguments', () => {
		for (const nu of [1, 2, 3, 10, 100, 1000, 100000]) {
			for (let k = -6; k <= 6; k += 0.5) {
				const value = F(-Math.pow(10, k), nu);
				expect(Number.isNaN(value)).toBe(false);
				expect(Number.isFinite(value)).toBe(true);
				expect(value).toBeGreaterThanOrEqual(0);
				expect(value).toBeLessThanOrEqual(0.5);
			}
		}
	});
});

describe('student-t module', () => {
	test('has no import statements', async () => {
		const source = await Bun.file(new URL('./student-t.ts', import.meta.url)).text();
		expect(source.match(/^import\s/gm)).toBeNull();
		expect(source).not.toMatch(/\bimport\s*\(/);
	});
});
