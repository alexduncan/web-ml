import { describe, expect, test } from 'bun:test';
import { classPriorProblem, effectivePriorOption, resolveClassPrior } from './class-prior';
import type { ClassificationLabel } from '../../types';

const name = 'classPrior';
const labels = ['a', 'b'];
const invalidShape = 'classPrior must be an array of numbers, a plain record or null.';
const invalidValue = 'classPrior must contain only finite non-negative numbers.';
const allZero = 'classPrior must contain at least one positive value for the observed classes';

describe('Naive Bayes prior validation', () => {
	test('copies values in observed class order without normalising', () => {
		const ordered = [2, 10];
		const array = resolveClassPrior([0.8, 0.2], name, ordered, ordered);
		expect(array).toEqual(new Float64Array([0.8, 0.2]));
		expect(resolveClassPrior({ '10': 0.2, '2': 0.8 }, name, ordered, ordered)).toEqual(array);
		expect(
			resolveClassPrior({ true: 1, false: 0 }, name, [false, true], [false, true])
		).toEqual(new Float64Array([0, 1]));
		expect(resolveClassPrior([2, 8], name, labels, labels)).toEqual(new Float64Array([2, 8]));
		expect(resolveClassPrior([1, 0], name, labels, labels)).toEqual(new Float64Array([1, 0]));
		expect(resolveClassPrior(null, name, labels, labels)).toBeNull();
		expect(resolveClassPrior(undefined, name, labels, labels)).toBeNull();
	});

	test('preserves ordinary own keys and ignores entries for unobserved axis labels', () => {
		const record: unknown = JSON.parse('{"constructor":2,"toString":1,"__proto__":0}');
		const observed = ['__proto__', 'constructor', 'toString'];
		expect(resolveClassPrior(record, name, observed, observed)).toEqual(
			new Float64Array([0, 2, 1])
		);
		expect(resolveClassPrior({ a: 1, b: 1, c: 2 }, name, labels, [...labels, 'c'])).toEqual(
			new Float64Array([1, 1])
		);
		const nullPrototype = Object.assign(Object.create(null) as Record<string, number>, {
			a: 1,
			b: 0
		});
		expect(resolveClassPrior(nullPrototype, name, labels, labels)).toEqual(
			new Float64Array([1, 0])
		);
	});

	class ArrayLikePrior {
		readonly 0 = 1;
		readonly 1 = 1;
		readonly length = 2;
	}

	const requestFailures: readonly [
		description: string,
		value: unknown,
		message: string,
		axis?: readonly ClassificationLabel[]
	][] = [
		['Map', new Map(), invalidShape],
		['array-like instance', new ArrayLikePrior(), invalidShape],
		['custom prototype', Object.create({ a: 1, b: 1 }) as unknown, invalidShape],
		['string', 'uniform', invalidShape],
		['one-entry array', [1], 'classPrior must contain at least two values.'],
		['sparse array', Array<unknown>(2), 'classPrior must not be sparse.'],
		...[-1, NaN, Infinity].flatMap((value): [string, unknown, string][] => [
			[`array value ${value}`, [value, 1], invalidValue],
			[`record value ${value}`, { a: value, b: 1 }, invalidValue]
		]),
		['empty record', {}, 'classPrior must contain at least one key.'],
		['unknown key', { z: 1 }, 'classPrior key "z" does not match a class label.'],
		[
			'ambiguous key',
			{ '1': 1 },
			'classPrior key "1" matches more than one class label.',
			[1, '1']
		]
	];
	for (const [description, value, message, axis = labels] of requestFailures) {
		test(`rejects ${description}`, () => {
			expect(classPriorProblem(value, name, axis)).toBe(message);
			expect(() => resolveClassPrior(value, name, axis, axis, 'fold')).toThrow(
				new Error(message)
			);
		});
	}

	test('reports fit-level errors with the applicable context', () => {
		for (const context of [undefined, 'fold']) {
			const suffix = context === undefined ? '' : ` in the ${context}`;
			expect(() => resolveClassPrior([1, 2, 3], name, labels, labels, context)).toThrow(
				new Error(
					`classPrior must contain one value for each of the 2 observed classes${suffix}.`
				)
			);
			expect(() => resolveClassPrior({ a: 1 }, name, labels, labels, context)).toThrow(
				new Error(`classPrior has no entry for class label "b"${suffix}.`)
			);
			for (const value of [[0, 0], { a: 0, b: 0 }, { a: 0, b: 0, c: 1 }])
				expect(() =>
					resolveClassPrior(value, name, labels, [...labels, 'c'], context)
				).toThrow(new Error(`${allZero}${suffix}.`));
		}
	});

	test('uses the Gaussian primary option when supplied and the alias when it is null or omitted', () => {
		const classPrior = [0.3, 0.7];
		const priors = [0.9, 0.1];
		expect(effectivePriorOption('gaussian-nb', { classPrior, priors })).toEqual({
			name: 'classPrior',
			value: classPrior
		});
		for (const options of [{ classPrior: null, priors }, { priors }])
			expect(effectivePriorOption('gaussian-nb', options)).toEqual({
				name: 'priors',
				value: priors
			});
		for (const algorithm of ['multinomial-nb', 'bernoulli-nb'] as const) {
			expect(effectivePriorOption(algorithm, { classPrior, priors })).toEqual({
				name: 'classPrior',
				value: classPrior
			});
			expect(effectivePriorOption(algorithm, { priors })).toEqual({
				name: 'classPrior',
				value: undefined
			});
		}
	});
});
