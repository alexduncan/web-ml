import { describe, expect, test } from 'bun:test';
import { TrainingError } from '../training/errors';
import {
	bayesianCorrelatedTTest,
	correctedResampledTTest,
	type TTestAlternative
} from './model-comparison';

const A1 = [0.82, 0.79, 0.85, 0.81, 0.84, 0.8, 0.83, 0.86, 0.78, 0.82];
const B1 = [0.8, 0.78, 0.81, 0.8, 0.82, 0.79, 0.8, 0.83, 0.79, 0.8];
const A3 = [0.71, 0.74, 0.69, 0.72, 0.7, 0.73, 0.68, 0.71, 0.75, 0.7, 0.72, 0.69, 0.74, 0.71, 0.7];
const B3 = [0.72, 0.73, 0.71, 0.73, 0.7, 0.74, 0.7, 0.72, 0.74, 0.72, 0.71, 0.71, 0.75, 0.72, 0.71];
const A4 = [0.9, 0.7];
const B4 = [0.8, 0.75];

interface BayesianCase {
	readonly name: string;
	readonly a: number[];
	readonly b: number[];
	readonly rope: number;
	readonly testFraction: number;
	readonly lower: number;
	readonly equivalent: number;
	readonly higher: number;
	readonly meanDifference: number;
	readonly scale: number;
	readonly dof: number;
}

const bayesianCases: readonly BayesianCase[] = [
	{
		name: 'E1',
		a: A1,
		b: B1,
		rope: 0.01,
		testFraction: 0.1,
		lower: 0.0009146600970000307,
		equivalent: 0.12135637999283277,
		higher: 0.8777289599101672,
		meanDifference: 0.01799999999999997,
		scale: 0.006425258797689306,
		dof: 9
	},
	{
		name: 'E2',
		a: A1,
		b: B1,
		rope: 0,
		testFraction: 0.1,
		lower: 0.010331922958398077,
		equivalent: 0,
		higher: 0.989668077041602,
		meanDifference: 0.01799999999999997,
		scale: 0.006425258797689306,
		dof: 9
	},
	{
		name: 'E3',
		a: A3,
		b: B3,
		rope: 0.005,
		testFraction: 0.2,
		lower: 0.6850220557308223,
		equivalent: 0.2894922322808796,
		higher: 0.025485711988298076,
		meanDifference: -0.008,
		scale: 0.00609058602231658,
		dof: 14
	},
	{
		name: 'E4',
		a: A4,
		b: B4,
		rope: 0,
		testFraction: 0.5,
		lower: 0.4394811408381617,
		equivalent: 0,
		higher: 0.5605188591618383,
		meanDifference: 0.024999999999999967,
		scale: 0.1299038105676658,
		dof: 1
	},
	{
		name: 'E5',
		a: A1,
		b: B1,
		rope: 0.01,
		testFraction: 0.3,
		lower: 0.011164281191310466,
		equivalent: 0.21462563443005556,
		higher: 0.774210084378634,
		meanDifference: 0.01799999999999997,
		scale: 0.01016686182482476,
		dof: 9
	}
];

interface CorrectedCase {
	readonly name: string;
	readonly a: number[];
	readonly b: number[];
	readonly testFraction: number;
	readonly statistic: number;
	readonly twoSided: number;
	readonly less: number;
	readonly greater: number;
	readonly scale: number;
}

const correctedCases: readonly CorrectedCase[] = [
	{
		name: 'N1',
		a: A1,
		b: B1,
		testFraction: 0.1,
		statistic: 2.801443578657602,
		twoSided: 0.020663845916796153,
		less: 0.989668077041602,
		greater: 0.010331922958398077,
		scale: 0.006425258797689306
	},
	{
		name: 'N3',
		a: A3,
		b: B3,
		testFraction: 0.2,
		statistic: -1.3135025054546665,
		twoSided: 0.21013337706845914,
		less: 0.10506668853422957,
		greater: 0.8949333114657705,
		scale: 0.00609058602231658
	},
	{
		name: 'N4',
		a: A4,
		b: B4,
		testFraction: 0.5,
		statistic: 0.19245008972987498,
		twoSided: 0.8789622816763234,
		less: 0.5605188591618383,
		greater: 0.4394811408381617,
		scale: 0.1299038105676658
	}
];

const alternatives: readonly TTestAlternative[] = ['two-sided', 'less', 'greater'];

function seededPairs(count: number) {
	let state = 2463534242;
	const next = (): number => {
		state ^= state << 13;
		state >>>= 0;
		state ^= state >>> 17;
		state ^= state << 5;
		state >>>= 0;
		return state / 4294967296;
	};
	const pairs: {
		a: number[];
		b: number[];
		rope: number;
		testFraction: number;
	}[] = [];
	for (let i = 0; i < count; i++) {
		const n = 2 + Math.floor(next() * 39);
		const a: number[] = [];
		const b: number[] = [];
		for (let j = 0; j < n; j++) {
			a.push(0.5 + next() * 0.5);
			b.push(0.5 + next() * 0.5);
		}
		pairs.push({
			a,
			b,
			rope: next() * 0.05,
			testFraction: 0.05 + next() * 0.45
		});
	}
	return pairs;
}

function expectSwapSymmetry(a: number[], b: number[], rope: number, testFraction: number): void {
	const forward = bayesianCorrelatedTTest(a, b, { rope, testFraction });
	const swapped = bayesianCorrelatedTTest(b, a, { rope, testFraction });
	expect(swapped.probabilityLower === forward.probabilityHigher).toBe(true);
	expect(swapped.probabilityHigher === forward.probabilityLower).toBe(true);
	expect(swapped.meanDifference === -forward.meanDifference).toBe(true);
	expect(swapped.probabilityEquivalent === forward.probabilityEquivalent).toBe(true);
	expect(swapped.scale === forward.scale).toBe(true);
	expect(swapped.degreesOfFreedom === forward.degreesOfFreedom).toBe(true);
	expectCorrectedSwap(a, b, testFraction);
}

function expectCorrectedSwap(a: number[], b: number[], testFraction: number): void {
	const run = (x: number[], y: number[], alternative: TTestAlternative) =>
		correctedResampledTTest(x, y, { testFraction, alternative });
	const twoForward = run(a, b, 'two-sided');
	const twoSwapped = run(b, a, 'two-sided');
	expect(twoSwapped.statistic === -twoForward.statistic).toBe(true);
	expect(twoSwapped.pValue === twoForward.pValue).toBe(true);
	expect(run(b, a, 'less').pValue === run(a, b, 'greater').pValue).toBe(true);
	expect(run(b, a, 'greater').pValue === run(a, b, 'less').pValue).toBe(true);
}

describe('bayesianCorrelatedTTest reference values', () => {
	for (const c of bayesianCases) {
		test(`${c.name} matches the reference`, () => {
			const result = bayesianCorrelatedTTest(c.a, c.b, {
				rope: c.rope,
				testFraction: c.testFraction
			});
			expect(Math.abs(result.probabilityLower - c.lower)).toBeLessThan(1e-12);
			expect(Math.abs(result.probabilityEquivalent - c.equivalent)).toBeLessThan(1e-12);
			expect(Math.abs(result.probabilityHigher - c.higher)).toBeLessThan(1e-12);
			expect(Math.abs(result.meanDifference - c.meanDifference)).toBeLessThan(1e-12);
			expect(Math.abs(result.scale - c.scale)).toBeLessThan(1e-12);
			expect(result.degreesOfFreedom).toBe(c.dof);
			if (c.rope === 0) {
				expect(result.probabilityEquivalent).toBe(0);
			}
		});
	}

	test('probabilities sum to one and lie in [0, 1]', () => {
		const inputs = [
			...bayesianCases.map((c) => ({
				a: c.a,
				b: c.b,
				rope: c.rope,
				testFraction: c.testFraction
			})),
			...seededPairs(50)
		];
		for (const input of inputs) {
			const r = bayesianCorrelatedTTest(input.a, input.b, input);
			expect(
				Math.abs(r.probabilityLower + r.probabilityEquivalent + r.probabilityHigher - 1)
			).toBeLessThan(1e-12);
			for (const p of [r.probabilityLower, r.probabilityEquivalent, r.probabilityHigher]) {
				expect(p).toBeGreaterThanOrEqual(0);
				expect(p).toBeLessThanOrEqual(1);
			}
		}
	});
});

describe('correctedResampledTTest reference values', () => {
	for (const c of correctedCases) {
		test(`${c.name} matches the reference for every alternative`, () => {
			const dof = c.a.length - 1;
			const two = correctedResampledTTest(c.a, c.b, { testFraction: c.testFraction });
			expect(two.alternative).toBe('two-sided');
			expect(Math.abs(two.statistic - c.statistic)).toBeLessThan(1e-12);
			expect(Math.abs(two.pValue - c.twoSided)).toBeLessThan(1e-12);
			expect(two.degreesOfFreedom).toBe(dof);
			expect(Math.abs(two.standardError - c.scale)).toBeLessThan(1e-12);
			const less = correctedResampledTTest(c.a, c.b, {
				testFraction: c.testFraction,
				alternative: 'less'
			});
			expect(Math.abs(less.pValue - c.less)).toBeLessThan(1e-12);
			expect(less.alternative).toBe('less');
			const greater = correctedResampledTTest(c.a, c.b, {
				testFraction: c.testFraction,
				alternative: 'greater'
			});
			expect(Math.abs(greater.pValue - c.greater)).toBeLessThan(1e-12);
		});
	}
});

describe('swap symmetry', () => {
	test('is exact on the reference and seeded inputs', () => {
		for (const c of bayesianCases) {
			expectSwapSymmetry(c.a, c.b, c.rope, c.testFraction);
		}
		for (const c of correctedCases) {
			expectCorrectedSwap(c.a, c.b, c.testFraction);
		}
		for (const pair of seededPairs(50)) {
			expectSwapSymmetry(pair.a, pair.b, pair.rope, pair.testFraction);
		}
	});
});

describe('zero variance', () => {
	const a = [0.8, 0.8, 0.8];
	const rows = [
		{ b: [0.7, 0.7, 0.7], rope: 0.05, p: [0, 0, 1], statistic: Infinity, t: [0, 1, 0] },
		{ b: [0.9, 0.9, 0.9], rope: 0.05, p: [1, 0, 0], statistic: -Infinity, t: [0, 0, 1] },
		{ b: [0.78, 0.78, 0.78], rope: 0.05, p: [0, 1, 0], statistic: Infinity, t: [0, 1, 0] },
		{ b: [0.8, 0.8, 0.8], rope: 0, p: [0, 1, 0], statistic: 0, t: [1, 0.5, 0.5] }
	];
	rows.forEach((row, index) => {
		test(`Z${index + 1} returns point-mass results`, () => {
			const bayes = bayesianCorrelatedTTest(a, row.b, { rope: row.rope, testFraction: 0.2 });
			expect(bayes.probabilityLower === row.p[0]).toBe(true);
			expect(bayes.probabilityEquivalent === row.p[1]).toBe(true);
			expect(bayes.probabilityHigher === row.p[2]).toBe(true);
			expect(bayes.scale).toBe(0);
			expect(bayes.degreesOfFreedom).toBe(2);
			expect(Number.isFinite(bayes.meanDifference)).toBe(true);
			const two = correctedResampledTTest(a, row.b, { testFraction: 0.2 });
			const less = correctedResampledTTest(a, row.b, {
				testFraction: 0.2,
				alternative: 'less'
			});
			const greater = correctedResampledTTest(a, row.b, {
				testFraction: 0.2,
				alternative: 'greater'
			});
			expect(two.statistic === row.statistic).toBe(true);
			expect(two.standardError).toBe(0);
			expect(two.degreesOfFreedom).toBe(2);
			expect(two.pValue === row.t[0]).toBe(true);
			expect(less.pValue === row.t[1]).toBe(true);
			expect(greater.pValue === row.t[2]).toBe(true);
			expectSwapSymmetry(a, row.b, row.rope, 0.2);
		});
	});

	test('mean differences keep their exact rounding', () => {
		expect(
			bayesianCorrelatedTTest(a, [0.7, 0.7, 0.7], { rope: 0.05, testFraction: 0.2 })
				.meanDifference
		).toBe(0.8 - 0.7);
	});
});

describe('monotonicity and ordering', () => {
	test('scale grows with testFraction', () => {
		const scales = [0.1, 0.3, 0.6].map(
			(testFraction) => bayesianCorrelatedTTest(A1, B1, { rope: 0.01, testFraction }).scale
		);
		expect(scales[0]).toBeLessThan(scales[1] as number);
		expect(scales[1]).toBeLessThan(scales[2] as number);
	});

	test('probabilityEquivalent does not decrease as rope grows', () => {
		let previous = -1;
		for (const rope of [0, 0.005, 0.01, 0.05]) {
			const value = bayesianCorrelatedTTest(A1, B1, {
				rope,
				testFraction: 0.1
			}).probabilityEquivalent;
			expect(value).toBeGreaterThanOrEqual(previous);
			previous = value;
		}
	});

	test('probabilities and p-values are monotone in the mean difference', () => {
		let previousLower = Infinity;
		let previousHigher = -Infinity;
		let previousGreater = Infinity;
		let previousLess = -Infinity;
		for (let k = -5; k <= 5; k++) {
			const a = A1.map((v) => v + k / 100);
			const bayes = bayesianCorrelatedTTest(a, B1, { rope: 0.01, testFraction: 0.1 });
			const greater = correctedResampledTTest(a, B1, {
				testFraction: 0.1,
				alternative: 'greater'
			}).pValue;
			const less = correctedResampledTTest(a, B1, {
				testFraction: 0.1,
				alternative: 'less'
			}).pValue;
			expect(bayes.probabilityLower).toBeLessThanOrEqual(previousLower);
			expect(bayes.probabilityHigher).toBeGreaterThanOrEqual(previousHigher);
			expect(greater).toBeLessThanOrEqual(previousGreater);
			expect(less).toBeGreaterThanOrEqual(previousLess);
			previousLower = bayes.probabilityLower;
			previousHigher = bayes.probabilityHigher;
			previousGreater = greater;
			previousLess = less;
		}
		expect(previousLower).toBeGreaterThan(0);
		expect(previousGreater).toBeGreaterThan(0);
	});

	test('permuting pairs changes nothing beyond rounding', () => {
		const order = [3, 7, 0, 9, 1, 5, 2, 8, 4, 6];
		const a = order.map((i) => A1[i] as number);
		const b = order.map((i) => B1[i] as number);
		const options = { rope: 0.01, testFraction: 0.1 };
		const base = bayesianCorrelatedTTest(A1, B1, options);
		const permuted = bayesianCorrelatedTTest(a, b, options);
		for (const key of [
			'probabilityLower',
			'probabilityEquivalent',
			'probabilityHigher',
			'meanDifference',
			'scale'
		] as const) {
			expect(Math.abs(base[key] - permuted[key])).toBeLessThan(1e-12);
		}
		const corrected = correctedResampledTTest(A1, B1, { testFraction: 0.1 });
		const correctedPermuted = correctedResampledTTest(a, b, { testFraction: 0.1 });
		expect(Math.abs(corrected.pValue - correctedPermuted.pValue)).toBeLessThan(1e-12);
		expect(Math.abs(corrected.statistic - correctedPermuted.statistic)).toBeLessThan(1e-12);
	});
});

describe('validation', () => {
	function expectInvalid(call: () => unknown, parameter: string): void {
		let caught: unknown;
		try {
			call();
		} catch (error) {
			caught = error;
		}
		expect(caught).toBeInstanceOf(TrainingError);
		expect((caught as TrainingError).code).toBe('invalid-request');
		expect((caught as TrainingError).message).toContain(parameter);
	}
	const ok = { rope: 0.01, testFraction: 0.1 };
	const bayes = (a: unknown, b: unknown, options: unknown) => () =>
		bayesianCorrelatedTTest(a as number[], b as number[], options as typeof ok);
	const corrected = (a: unknown, b: unknown, options: unknown) => () =>
		correctedResampledTTest(a as number[], b as number[], options as { testFraction: number });

	test('rule 1: options', () => {
		expectInvalid(bayes(A1, B1, null), 'options');
		expectInvalid(corrected(A1, B1, null), 'options');
		expectInvalid(bayes(A1, B1, undefined), 'options');
	});

	test('rule 2: scores must be array-like objects', () => {
		expectInvalid(bayes('abc', B1, ok), 'scoresA');
		expectInvalid(bayes(A1, 'abc', ok), 'scoresB');
		expectInvalid(bayes(null, B1, ok), 'scoresA');
		expectInvalid(bayes({ length: -1 }, B1, ok), 'scoresA');
		expectInvalid(bayes(A1, { length: 1.5 }, ok), 'scoresB');
	});

	test('rule 3 and 4: lengths', () => {
		expectInvalid(bayes([1, 2, 3], [1, 2, 3, 4], ok), 'length');
		expectInvalid(bayes([1], [1, 2], ok), 'length');
		expectInvalid(bayes([1], [1], ok), 'at least 2');
		expectInvalid(bayes([], [], ok), 'at least 2');
		expectInvalid(corrected([1], [1], { testFraction: 0.1 }), 'at least 2');
	});

	test('rule 5: rope', () => {
		for (const rope of [-0.01, Number.NaN, Infinity]) {
			expectInvalid(bayes(A1, B1, { rope, testFraction: 0.1 }), 'rope');
		}
		expectInvalid(bayes(A1, B1, { testFraction: 0.1 }), 'rope');
	});

	test('rule 6: testFraction', () => {
		for (const testFraction of [0, 1, -0.1, Number.NaN]) {
			expectInvalid(bayes(A1, B1, { rope: 0.01, testFraction }), 'testFraction');
			expectInvalid(corrected(A1, B1, { testFraction }), 'testFraction');
		}
		expectInvalid(corrected(A1, B1, {}), 'testFraction');
	});

	test('rule 7: alternative', () => {
		expectInvalid(corrected(A1, B1, { testFraction: 0.1, alternative: 'both' }), 'alternative');
	});

	test('rule 8: scores must be finite numbers', () => {
		expectInvalid(bayes([0.5, Number.NaN], [0.5, 0.5], ok), 'scoresA');
		expectInvalid(bayes([0.5, 0.5], [0.5, Infinity], ok), 'scoresB');
		expectInvalid(bayes([0.5, '0.6'], [0.5, 0.5], ok), 'scoresA');
		expectInvalid(corrected([0.5, 0.5], [0.5, null], { testFraction: 0.1 }), 'scoresB');
	});

	test('rule 9: overflowing differences', () => {
		expectInvalid(bayes([1.7e308, -1.7e308], [-1.7e308, 1.7e308], ok), 'difference');
		expectInvalid(
			corrected([1.7e308, -1.7e308], [-1.7e308, 1.7e308], { testFraction: 0.1 }),
			'difference'
		);
	});

	test('reports the earliest failing rule', () => {
		expectInvalid(bayes([1], [1, 2], { rope: -1, testFraction: 5 }), 'length');
		expectInvalid(bayes(A1, B1, { rope: -1, testFraction: 5 }), 'rope');
		expectInvalid(
			bayes([Number.NaN, 1], [1, 1], { rope: 0.01, testFraction: 5 }),
			'testFraction'
		);
		expectInvalid(
			corrected([Number.NaN, 1], [1, 1], { testFraction: 0.1, alternative: 'x' }),
			'alternative'
		);
	});

	test('variance overflow is a numerical failure', () => {
		for (const call of [
			bayes([1e308, -1e308], [0, 0], ok),
			corrected([1e308, -1e308], [0, 0], { testFraction: 0.1 })
		]) {
			let caught: unknown;
			try {
				call();
			} catch (error) {
				caught = error;
			}
			expect(caught).toBeInstanceOf(TrainingError);
			expect((caught as TrainingError).code).toBe('numerical-failure');
		}
	});
});

describe('input handling', () => {
	test('accepts typed arrays and array-likes without mutating them', () => {
		const options = { rope: 0.01, testFraction: 0.1 };
		const expected = bayesianCorrelatedTTest(A1, B1, options);
		const correctedExpected = correctedResampledTTest(A1, B1, { testFraction: 0.1 });
		const a64 = Float64Array.from(A1);
		const b64 = Float64Array.from(B1);
		expect(bayesianCorrelatedTTest(a64, b64, options)).toEqual(expected);
		const arrayLike = (values: number[]) => {
			const object: Record<number, number> & { length: number } = { length: values.length };
			values.forEach((value, index) => {
				object[index] = value;
			});
			return object;
		};
		expect(bayesianCorrelatedTTest(arrayLike(A1), arrayLike(B1), options)).toEqual(expected);
		expect(correctedResampledTTest(a64, b64, { testFraction: 0.1 })).toEqual(correctedExpected);
		expect([...a64]).toEqual(A1);
		expect([...b64]).toEqual(B1);

		const a32 = Float32Array.from(A1);
		const b32 = Float32Array.from(B1);
		const fromFloat32 = bayesianCorrelatedTTest(a32, b32, options);
		const viaArrays = bayesianCorrelatedTTest([...a32], [...b32], options);
		expect(fromFloat32).toEqual(viaArrays);
	});

	test('does not mutate plain arrays and results are structured-cloneable', () => {
		const a = [...A1];
		const b = [...B1];
		const result = bayesianCorrelatedTTest(a, b, { rope: 0.01, testFraction: 0.1 });
		const corrected = correctedResampledTTest(a, b, { testFraction: 0.1 });
		expect(a).toEqual(A1);
		expect(b).toEqual(B1);
		expect(structuredClone(result)).toEqual(result);
		expect(structuredClone(corrected)).toEqual(corrected);
	});
});

describe('runtime independence', () => {
	test('runs without Worker and imports only errors and the Student-t module', async () => {
		const original = globalThis.Worker;
		// @ts-expect-error Worker is removed to prove the functions need no worker.
		globalThis.Worker = undefined;
		try {
			expect(globalThis.Worker).toBeUndefined();
			const bayes = bayesianCorrelatedTTest(A1, B1, { rope: 0.01, testFraction: 0.1 });
			expect(bayes.degreesOfFreedom).toBe(9);
			const corrected = correctedResampledTTest(A1, B1, { testFraction: 0.1 });
			expect(corrected.degreesOfFreedom).toBe(9);
		} finally {
			globalThis.Worker = original;
		}
		const source = await Bun.file(new URL('./model-comparison.ts', import.meta.url)).text();
		const imports = [...source.matchAll(/^import\s+(?!type\b)[^;]*from\s+'([^']+)'/gm)].map(
			(match) => match[1]
		);
		expect(imports).toEqual(['../training/errors', './student-t']);
	});
});
