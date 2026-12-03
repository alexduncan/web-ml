import { describe, expect, it } from 'bun:test';
import * as root from '../../index';
import type { ClassificationLabel } from '../types';
import { tabularDefaultsGolden } from '../../test/tabular-fixtures';
import { validateMetadata } from './training-engine';
import {
	encodeTabularFeatures,
	assertTabularOptions,
	fitTabularPreprocessor,
	FittedTabularPreprocessor,
	resolveTabularOptions,
	type TabularColumnInput,
	type TabularPreprocessingOptions,
	type TabularRows
} from './tabular-preprocessing';

function fit(
	rows: TabularRows,
	columns: readonly TabularColumnInput[],
	standardize = false,
	context?: string
) {
	const encoded = encodeTabularFeatures(rows, columns);
	return {
		encoded,
		preprocessor: fitTabularPreprocessor(
			encoded.features,
			rows.length,
			{ columns: encoded.columns, standardize },
			context
		)
	};
}

function codeOf(error: unknown): unknown {
	return (error as { code?: unknown }).code;
}

function expectCode(action: () => unknown, code: string): void {
	try {
		action();
	} catch (error) {
		expect(codeOf(error)).toBe(code);
		return;
	}
	throw new Error(`Expected ${code}.`);
}

const numeric = (name: string) => ({ name, kind: 'numeric' as const });
const categorical = (name: string, categories?: ClassificationLabel[]) => ({
	name,
	kind: 'categorical' as const,
	...(categories ? { categories } : {})
});

describe('configurable fitting', () => {
	function configured(
		rows: TabularRows,
		columns: readonly TabularColumnInput[],
		options: Omit<TabularPreprocessingOptions, 'columns'>
	) {
		const encoded = encodeTabularFeatures(rows, columns);
		return {
			encoded,
			preprocessor: fitTabularPreprocessor(
				encoded.features,
				rows.length,
				{ columns: encoded.columns, ...options },
				'fit fold'
			)
		};
	}
	it('uses exact median midpoints and deterministic numeric imputation', () => {
		const cases: [number[], number][] = [
			[[1, 2], 1.5],
			[[-3, -1], -2],
			[[3, 1, 2], 2],
			[[-Number.MAX_VALUE, Number.MAX_VALUE], 0],
			[[Number.MAX_VALUE, Number.MAX_VALUE], Number.MAX_VALUE],
			[[Number.MAX_VALUE / 2, Number.MAX_VALUE], Number.MAX_VALUE * 0.75],
			[[Number.MIN_VALUE, Number.MIN_VALUE], Number.MIN_VALUE]
		];
		for (const [values, expected] of cases) {
			const fitted = configured(
				values.map((v) => [v]),
				[numeric('x')],
				{ numeric: { imputation: { strategy: 'median' } } }
			).preprocessor;
			expect(Array.from(fitted.transform([[null]]).data)).toEqual([expected]);
		}
		const mode = configured([[2], [1], [2], [1], [null]], [numeric('x')], {
			numeric: { imputation: { strategy: 'most-frequent' } }
		}).preprocessor;
		expect(Array.from(mode.transform([[null]]).data)).toEqual([1]);
		const constant = configured([[null], [null]], [numeric('x')], {
			numeric: { imputation: { strategy: 'constant', fillValue: 7 }, missingIndicator: true }
		}).preprocessor;
		expect(Array.from(constant.transform([[null], [7]]).data)).toEqual([7, 1, 7, 0]);
	});
	it('scales without clipping and always emits missing indicators', () => {
		const p = configured([[2], [4], [6]], [numeric('x')], {
			numeric: { scaling: 'min-max', missingIndicator: true }
		}).preprocessor;
		expect(Array.from(p.transform([[6], [8], [null]]).data)).toEqual([1, 0, 1.5, 0, 0.5, 1]);
		expect(p.featureNamesOut).toEqual(['["x"]', '["x",{"missing":true}]']);
		expect(
			Array.from(
				configured([[2], [2]], [numeric('x')], {
					numeric: { scaling: 'min-max' }
				}).preprocessor.transform([[2]]).data
			)
		).toEqual([0]);
		expectCode(
			() =>
				configured([[-Number.MAX_VALUE], [Number.MAX_VALUE]], [numeric('x')], {
					numeric: { scaling: 'min-max' }
				}),
			'numerical-failure'
		);
	});
	it('groups rare levels, retains mapping and distinguishes unknowns', () => {
		const rows: TabularRows = [['blue'], ['blue'], ['blue'], ['red'], ['red'], ['green']];
		const create = (encoding: {
			kind: 'one-hot';
			minFrequency?: number;
			maxCategories?: number;
			unknown?: 'ignore' | 'error';
		}) =>
			configured(rows, [categorical('c', ['blue', 'red', 'green', 'violet'])], {
				categorical: { encoding, missingIndicator: true }
			});
		const p = create({ kind: 'one-hot', minFrequency: 2 }).preprocessor;
		expect(p.featureNamesOut).toEqual([
			'["c","blue"]',
			'["c","red"]',
			'["c",{"infrequent":true}]',
			'["c",{"missing":true}]'
		]);
		expect(p.outputColumns).toEqual([
			{ source: 'c', sourceIndex: 0, role: 'category', category: 'blue' },
			{ source: 'c', sourceIndex: 0, role: 'category', category: 'red' },
			{ source: 'c', sourceIndex: 0, role: 'infrequent', categories: ['green'] },
			{ source: 'c', sourceIndex: 0, role: 'missing-indicator' }
		]);
		expect(Array.from(p.transform([['green'], ['violet'], [null]]).data)).toEqual([
			0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1
		]);
		expect(
			create({ kind: 'one-hot', minFrequency: 0.4 }).preprocessor.outputColumns[1]
		).toEqual({
			source: 'c',
			sourceIndex: 0,
			role: 'infrequent',
			categories: ['green', 'red']
		});
		expect(create({ kind: 'one-hot', maxCategories: 2 }).preprocessor.outputColumns[1]).toEqual(
			{ source: 'c', sourceIndex: 0, role: 'infrequent', categories: ['green', 'red'] }
		);
		const allRare = create({ kind: 'one-hot', minFrequency: 10 }).preprocessor;
		expect(allRare.outputColumns[0]).toEqual({
			source: 'c',
			sourceIndex: 0,
			role: 'infrequent',
			categories: ['blue', 'green', 'red']
		});
		const allFrequent = create({ kind: 'one-hot', minFrequency: 1 }).preprocessor;
		expect(allFrequent.outputColumns.some((column) => column.role === 'infrequent')).toBe(
			false
		);
		const strict = create({ kind: 'one-hot', minFrequency: 2, unknown: 'error' });
		for (const [codes, context, expected] of [
			[Float64Array.of(3), 'outer fold', 'violet'],
			[Float64Array.of(3), undefined, 'violet'],
			[Float64Array.of(-1), undefined, '-1'],
			[Float64Array.of(-1), 'validation rows', '-1']
		] as const) {
			try {
				strict.preprocessor.transformCoded(
					codes,
					1,
					strict.encoded.columns,
					new Float64Array(4),
					context
				);
				throw new Error('Expected failure');
			} catch (e) {
				expect(codeOf(e)).toBe('invalid-request');
				expect((e as Error).message).toContain(expected);
				if (context) expect((e as Error).message).toContain(context);
			}
		}
		try {
			strict.preprocessor.transform([['unknown literal']]);
			throw new Error('Expected failure');
		} catch (e) {
			expect(codeOf(e)).toBe('invalid-request');
			expect((e as Error).message).toContain('unknown literal');
		}
	});
	it('uses declared ordinal ordering, ties, scaling and constant categories', () => {
		const p = configured([['S'], ['M'], [null]], [categorical('size', ['S', 'M', 'L'])], {
			columnOptions: {
				size: {
					kind: 'categorical',
					encoding: { kind: 'ordinal', order: ['M', 'S', 'L'], unknownValue: -1 },
					scaling: 'min-max'
				}
			}
		}).preprocessor;
		expect(Array.from(p.transform([['M'], ['S'], ['L'], ['other'], [null]]).data)).toEqual([
			0, 1, 2, -1, 0
		]);
		const constant = configured([['a'], [null]], [categorical('c', ['a'])], {
			categorical: { imputation: { strategy: 'constant', fillValue: 'missing' } }
		}).preprocessor;
		expect(constant.featureNamesOut).toEqual(['["c","a"]', '["c","missing"]']);
		const strict = configured([['a']], [categorical('c', ['a'])], {
			columnOptions: {
				c: { kind: 'categorical', encoding: { kind: 'ordinal', order: ['a'] } }
			}
		}).preprocessor;
		expectCode(() => strict.transform([['unknown']]), 'invalid-request');
		const allMissing = configured([[null], [null]], [categorical('c', ['a'])], {
			categorical: { imputation: { strategy: 'constant', fillValue: 'missing' } }
		}).preprocessor;
		expect(Array.from(allMissing.transform([[null]]).data)).toEqual([1]);
		expectCode(
			() =>
				configured([[null]], [numeric('x')], {
					numeric: { imputation: { strategy: 'median' } }
				}),
			'invalid-request'
		);
		expectCode(() => configured([[null]], [categorical('c', ['a'])], {}), 'invalid-request');
		const tie = configured([['b'], ['a']], [categorical('c')], {
			categorical: { encoding: { kind: 'one-hot', maxCategories: 2 } }
		}).preprocessor;
		expect(tie.featureNamesOut).toEqual(['["c","a"]', '["c","b"]']);
		const capTie = configured([['c'], ['a'], ['b']], [categorical('c')], {
			categorical: { encoding: { kind: 'one-hot', maxCategories: 2 } }
		}).preprocessor;
		expect(capTie.outputColumns).toEqual([
			{ source: 'c', sourceIndex: 0, role: 'category', category: 'a' },
			{ source: 'c', sourceIndex: 0, role: 'infrequent', categories: ['b', 'c'] }
		]);
	});
	it('validates ordinal constant imputation membership when restoring state', () => {
		for (const unknownValue of [null, -1]) {
			const state = {
				version: 2,
				columns: [
					{
						kind: 'categorical',
						name: 'size',
						imputation: { strategy: 'constant', value: 'outside' },
						missingIndicator: false,
						encoding: {
							kind: 'ordinal',
							order: ['S', 'M'],
							unknownValue,
							scaling: 'none',
							offset: 0,
							scale: 1
						}
					}
				]
			};
			expectCode(() => FittedTabularPreprocessor.fromJSON(state), 'invalid-request');
			state.columns[0]!.imputation.value = 'M';
			const restored = FittedTabularPreprocessor.fromJSON(state);
			expect(Array.from(restored.transform([[null]]).data)).toEqual([1]);
		}
	});
	it('preserves a version-1 unscaled snapshot irrespective of its stored scale', () => {
		const state = {
			version: 1,
			standardize: false,
			columns: [{ kind: 'numeric', name: 'x', mean: 3, scale: 2 }]
		};
		const p = FittedTabularPreprocessor.fromJSON(state);
		expect(Array.from(p.transform([[null], [4]]).data)).toEqual([3, 4]);
		expect(p.toJSON().columns[0]).toMatchObject({
			imputation: { strategy: 'mean', value: 3 },
			scaling: 'none',
			offset: 0,
			scale: 1
		});
		expect(FittedTabularPreprocessor.fromJSON(p.toJSON()).toJSON()).toEqual(p.toJSON());
	});
	it('retains version-1 validation and standardized conversion', () => {
		const good = structuredClone(tabularDefaultsGolden.standardState) as unknown as {
			version: number;
			standardize: unknown;
			columns: Record<string, unknown>[];
		};
		const mutations: ((s: typeof good) => void)[] = [
			(s) => {
				s.standardize = 'yes';
			},
			(s) => {
				s.columns = [];
			},
			(s) => {
				s.columns[0]!.mean = NaN;
			},
			(s) => {
				s.columns[0]!.mean = 'x';
			},
			(s) => {
				s.columns[0]!.scale = 0;
			},
			(s) => {
				s.columns[0]!.scale = -1;
			},
			(s) => {
				s.columns[0]!.scale = Infinity;
			},
			(s) => {
				s.columns[1]!.name = '';
			},
			(s) => {
				s.columns[1]!.name = 'value';
			},
			(s) => {
				s.columns[1]!.kind = 'ordinal';
			},
			(s) => {
				s.columns[1]!.categories = [];
			},
			(s) => {
				s.columns[1]!.categories = ['b', 'a'];
			},
			(s) => {
				s.columns[1]!.categories = ['a', 'a'];
			},
			(s) => {
				s.columns[1]!.categories = [{}];
			},
			(s) => {
				s.columns[1]!.mode = 'missing';
			},
			(s) => {
				s.columns[1]!.mode = 7;
			},
			(s) => {
				s.columns[1] = 5 as never;
			}
		];
		for (const change of mutations) {
			const input = structuredClone(good);
			change(input);
			expectCode(() => FittedTabularPreprocessor.fromJSON(input), 'invalid-request');
		}
		const restored = FittedTabularPreprocessor.fromJSON(good).toJSON();
		expect(restored.columns[0]).toMatchObject({
			imputation: { strategy: 'mean', value: 1 },
			scaling: 'standard',
			offset: 1,
			scale: 0.816496580927726
		});
	});
	it('fits only the supplied training subset for every strategy and grouping option', () => {
		const rows: TabularRows = [
			[1, 'b'],
			[2, 'a'],
			[null, null],
			[99, 'validation']
		];
		const source = encodeTabularFeatures(rows, [
			numeric('x'),
			categorical('c', ['a', 'b', 'validation'])
		]);
		const numericOptions: TabularPreprocessingOptions['numeric'][] = [
			{ imputation: { strategy: 'mean' }, scaling: 'standard' },
			{ imputation: { strategy: 'median' }, scaling: 'min-max' },
			{ imputation: { strategy: 'most-frequent' }, scaling: 'none' },
			{ imputation: { strategy: 'constant', fillValue: 4 } }
		];
		for (const numericOptionsItem of numericOptions)
			for (const encoding of [
				{ kind: 'one-hot', minFrequency: 2 },
				{ kind: 'one-hot', maxCategories: 2 }
			] as const) {
				const options = {
					columns: source.columns,
					numeric: numericOptionsItem,
					categorical: { encoding }
				};
				const before = fitTabularPreprocessor(
					source.features.slice(0, 6),
					3,
					options
				).toJSON();
				const changed = Float64Array.from(source.features);
				changed[6] = -100;
				changed[7] = 0;
				expect(fitTabularPreprocessor(changed.slice(0, 6), 3, options).toJSON()).toEqual(
					before
				);
			}
	});
	it('restores and rejects malformed version-2 state without retaining caller storage', () => {
		const p = configured([['a'], ['b'], [null]], [categorical('c')], {
			categorical: { encoding: { kind: 'one-hot', minFrequency: 2 } }
		}).preprocessor;
		const valid = p.toJSON();
		const mutations: ((s: { columns: Record<string, unknown>[] }) => void)[] = [
			(s) => {
				s.columns[0]!.missingIndicator = 'yes';
			},
			(s) => {
				s.columns[0]!.imputation = { strategy: 'other', value: 'a' };
			},
			(s) => {
				s.columns[0]!.imputation = { strategy: 'constant', value: {} };
			},
			(s) => {
				s.columns[0]!.encoding = {
					kind: 'one-hot',
					categories: [],
					infrequent: [],
					unknown: 'ignore'
				};
			},
			(s) => {
				s.columns[0]!.encoding = {
					kind: 'one-hot',
					categories: ['a'],
					infrequent: ['a'],
					unknown: 'ignore'
				};
			},
			(s) => {
				s.columns[0]!.encoding = {
					kind: 'one-hot',
					categories: ['a'],
					infrequent: [],
					unknown: 'bad'
				};
			},
			(s) => {
				s.columns[0]!.encoding = {
					kind: 'ordinal',
					order: ['a', 'a'],
					unknownValue: null,
					scaling: 'none',
					offset: 0,
					scale: 1
				};
			},
			(s) => {
				s.columns[0]!.encoding = {
					kind: 'ordinal',
					order: ['a'],
					unknownValue: Infinity,
					scaling: 'none',
					offset: 0,
					scale: 1
				};
			},
			(s) => {
				s.columns[0]!.encoding = {
					kind: 'ordinal',
					order: ['a'],
					unknownValue: null,
					scaling: 'none',
					offset: 1,
					scale: 1
				};
			}
		];
		for (const change of mutations) {
			const clone = structuredClone(valid) as unknown as {
				columns: Record<string, unknown>[];
			};
			change(clone);
			expectCode(() => FittedTabularPreprocessor.fromJSON(clone), 'invalid-request');
		}
		const restored = FittedTabularPreprocessor.fromJSON(valid);
		expect(Array.from(restored.transform([['a'], ['b'], [null]]).data)).toEqual(
			Array.from(p.transform([['a'], ['b'], [null]]).data)
		);
		expect(Object.isFrozen(restored.outputColumns)).toBe(true);
		expect(restored.outputColumns.every(Object.isFrozen)).toBe(true);
	});
});

describe('option validation', () => {
	const columns = [numeric('age'), categorical('colour', ['a', 'b'])];
	const validateBoth = (options: unknown) => {
		assertTabularOptions(options, 2);
		validateMetadata({
			algorithm: 'pca',
			data: { sampleCount: 2, featureCount: 2, targetCount: 0 },
			preprocessing: options
		} as never);
	};
	it('rejects invalid choices consistently before data is read', () => {
		const invalidOptions: unknown[] = [
			{ numeric: null },
			{ categorical: [] },
			{ columnOptions: null },
			{ columnOptions: [] },
			{ columnOptions: { absent: { kind: 'numeric' } } },
			{ columnOptions: { age: { kind: 'categorical' } } },
			{ standardize: true, numeric: { scaling: 'none' } },
			{ standardize: 'yes' },
			{ numeric: { imputation: { strategy: 'bad' } } },
			{ categorical: { imputation: { strategy: 'mean' } } },
			{ numeric: { imputation: { strategy: 'constant' } } },
			{ numeric: { imputation: { strategy: 'constant', fillValue: Infinity } } },
			{ categorical: { imputation: { strategy: 'constant', fillValue: {} } } },
			{ numeric: { scaling: 'bad' } },
			{ numeric: { missingIndicator: 1 } },
			{ categorical: { encoding: { kind: 'bad' } } },
			{ categorical: { encoding: { kind: 'ordinal', order: ['a', 'b'] } } },
			{ categorical: { encoding: { kind: 'one-hot', minFrequency: 0 } } },
			{ categorical: { encoding: { kind: 'one-hot', minFrequency: 1.5 } } },
			{ categorical: { encoding: { kind: 'one-hot', maxCategories: 1 } } },
			{ categorical: { encoding: { kind: 'one-hot', unknown: 'other' } } },
			{ columnOptions: { colour: { kind: 'categorical', scaling: 'standard' } } },
			...[
				{ kind: 'ordinal', order: [] },
				{ kind: 'ordinal', order: ['a', 'a'] },
				{ kind: 'ordinal', order: ['a', {}] },
				{ kind: 'ordinal', order: ['a'] },
				{ kind: 'ordinal', order: ['a', 'b'], unknownValue: Infinity },
				{ kind: 'ordinal', order: ['a', 'b'], minFrequency: 2 },
				{ kind: 'ordinal', order: ['a', 'b'], maxCategories: 2 },
				{ kind: 'ordinal', order: ['a', 'b'], unknown: 'ignore' }
			].map((encoding) => ({ columnOptions: { colour: { kind: 'categorical', encoding } } })),
			{
				columnOptions: {
					colour: {
						kind: 'categorical',
						encoding: { kind: 'ordinal', order: ['a', 'b'] },
						imputation: { strategy: 'constant', fillValue: 'missing' }
					}
				}
			}
		];
		for (const choice of invalidOptions) {
			const options = { columns, ...(choice as object) };
			expectCode(() => assertTabularOptions(options, 2), 'invalid-request');
			expectCode(
				() =>
					validateMetadata({
						algorithm: 'pca',
						data: { sampleCount: 2, featureCount: 2, targetCount: 0 },
						preprocessing: options
					} as never),
				'invalid-request'
			);
		}
	});
	it('uses only own entries and merges fields into frozen effective options', () => {
		const names = ['constructor', 'toString', 'hasOwnProperty', '__proto__', 'age'];
		const schema = names.map(numeric);
		for (const columnOptions of [
			undefined,
			{},
			Object.create({ age: { kind: 'numeric', scaling: 'min-max' } })
		]) {
			const options = { columns: schema, columnOptions };
			assertTabularOptions(options, names.length);
			validateMetadata({
				algorithm: 'pca',
				data: { sampleCount: 2, featureCount: names.length, targetCount: 0 },
				preprocessing: options
			} as never);
			expect(resolveTabularOptions(options).map((option) => option.scaling)).toEqual([
				'none',
				'none',
				'none',
				'none',
				'none'
			]);
		}
		const options = {
			columns: schema,
			standardize: true,
			numeric: { missingIndicator: true },
			columnOptions: JSON.parse(
				'{"__proto__":{"kind":"numeric","scaling":"min-max"},"age":{"kind":"numeric","imputation":{"strategy":"median"}}}'
			)
		};
		const resolved = resolveTabularOptions(options);
		expect(resolved.map((option) => option.scaling)).toEqual([
			'standard',
			'standard',
			'standard',
			'min-max',
			'standard'
		]);
		expect(resolved[4]).toEqual({
			kind: 'numeric',
			imputation: { strategy: 'median' },
			missingIndicator: true,
			scaling: 'standard'
		});
		expect(Object.isFrozen(resolved)).toBe(true);
		expect(Object.isFrozen(resolved[4])).toBe(true);
		assertTabularOptions(options, names.length);
		validateMetadata({
			algorithm: 'pca',
			data: { sampleCount: 2, featureCount: names.length, targetCount: 0 },
			preprocessing: options
		} as never);
		validateBoth({ columns });
	});
	it('ignores non-enumerable column entries before and after structured cloning', () => {
		const columnOptions = { colour: { kind: 'categorical', missingIndicator: true } };
		Object.defineProperty(columnOptions, 'age', {
			value: { kind: 'categorical' },
			enumerable: false
		});
		const options = { columns, columnOptions };
		for (const candidate of [options, structuredClone(options)]) {
			validateBoth(candidate);
			const resolved = resolveTabularOptions(candidate);
			expect(resolved[0]).toMatchObject({ kind: 'numeric', scaling: 'none' });
			expect(resolved[1]).toMatchObject({ kind: 'categorical', missingIndicator: true });
		}
	});
});

describe('tabular preprocessing exports', () => {
	it('publishes the packing helper and transformer at the package root', () => {
		expect(root.encodeTabularFeatures).toBe(encodeTabularFeatures);
		expect(root.FittedTabularPreprocessor).toBe(FittedTabularPreprocessor);
	});
});

describe('raw packing', () => {
	it('assigns first-seen codes, copies supplied dictionaries and marks missing cells as NaN', () => {
		const encoded = encodeTabularFeatures(
			[
				[21, 'blue'],
				[Number.NaN, 'red'],
				[null, null],
				[35, 'blue']
			],
			[numeric('age'), categorical('colour')]
		);
		expect(Array.from(encoded.features)).toEqual([
			21,
			0,
			Number.NaN,
			1,
			Number.NaN,
			Number.NaN,
			35,
			0
		]);
		expect(encoded.columns).toEqual([numeric('age'), categorical('colour', ['blue', 'red'])]);
		const supplied: ClassificationLabel[] = ['red', 'blue'];
		const again = encodeTabularFeatures(
			[
				[1, 'blue'],
				[2, 'green']
			],
			[numeric('age'), categorical('colour', supplied)]
		);
		// A literal absent from a supplied dictionary is the unknown sentinel -1.
		expect(Array.from(again.features)).toEqual([1, 1, 2, -1]);
		supplied.push('green');
		expect((again.columns[1] as { categories: ClassificationLabel[] }).categories).toEqual([
			'red',
			'blue'
		]);
		const owned = encodeTabularFeatures([], [numeric('x')]);
		expect(owned.features).toHaveLength(0);
	});

	it('rejects invalid schemas, categories, cells and ragged rows with invalid-request', () => {
		const rows: TabularRows = [[1, 'a']];
		const good = [numeric('x'), categorical('c')];
		const attempts: (() => unknown)[] = [
			() => encodeTabularFeatures(rows, []),
			() => encodeTabularFeatures(rows, [numeric('x'), numeric('x')]),
			() => encodeTabularFeatures(rows, [numeric(''), categorical('c')]),
			() =>
				encodeTabularFeatures(rows, [numeric('x'), { name: 'c', kind: 'other' } as never]),
			() => encodeTabularFeatures(rows, [numeric('x'), categorical('c', ['a', 'a'])]),
			() => encodeTabularFeatures(rows, [numeric('x'), categorical('c', [0, -0])]),
			() => encodeTabularFeatures(rows, [numeric('x'), categorical('c', [Number.NaN])]),
			() => encodeTabularFeatures(rows, [numeric('x'), categorical('c', [{} as never])]),
			() => encodeTabularFeatures([[1]], good),
			() => encodeTabularFeatures([[1, 'a', 2]], good),
			() => encodeTabularFeatures([[Number.POSITIVE_INFINITY, 'a']], good),
			() => encodeTabularFeatures([['1', 'a']], good),
			() => encodeTabularFeatures([[true, 'a']], good),
			() => encodeTabularFeatures([[1, Number.NaN]], good),
			() => encodeTabularFeatures([[1, Number.POSITIVE_INFINITY]], good),
			() => encodeTabularFeatures([[1, {} as never]], good),
			() => encodeTabularFeatures('rows' as never, good),
			() => encodeTabularFeatures([null as never], good)
		];
		for (const attempt of attempts) expectCode(attempt, 'invalid-request');
		// Strings are not trimmed or coerced: ' a' is its own literal.
		expect(
			Array.from(
				encodeTabularFeatures(
					[
						[1, 'a'],
						[1, ' a']
					],
					good
				).features
			)
		).toEqual([1, 0, 1, 1]);
	});
});

describe('fitting', () => {
	it('preserves the golden default feature bits and restores version-1 snapshots', () => {
		for (const standardize of [false, true]) {
			const { preprocessor } = fit(
				tabularDefaultsGolden.rows,
				tabularDefaultsGolden.columns,
				standardize
			);
			const values = preprocessor.transform(tabularDefaultsGolden.rows).data;
			const bits = new BigUint64Array(Float64Array.from(values).buffer);
			expect(Array.from(bits)).toEqual(
				standardize ? tabularDefaultsGolden.standardBits : tabularDefaultsGolden.plainBits
			);
			expect(preprocessor.featureNamesOut).toEqual(tabularDefaultsGolden.names);
			const restored = FittedTabularPreprocessor.fromJSON(
				standardize ? tabularDefaultsGolden.standardState : tabularDefaultsGolden.plainState
			);
			expect(preprocessor.toJSON()).toEqual(restored.toJSON());
			expect(
				Array.from(
					new BigUint64Array(
						Float64Array.from(restored.transform(tabularDefaultsGolden.rows).data)
							.buffer
					)
				)
			).toEqual(Array.from(bits));
		}
	});
	it('imputes means, standardises with the population deviation and keeps constants at scale one', () => {
		const { preprocessor } = fit([[1], [3], [null]], [numeric('x')], true);
		const state = preprocessor.toJSON();

		const column = state.columns[0]!;
		if (column.kind !== 'numeric') throw new Error('Expected a numeric column.');
		expect(column.imputation.value).toBe(2);
		expect(column.scale).toBeCloseTo(Math.sqrt(2 / 3), 12);
		const tensor = preprocessor.transform([[1], [3], [null]]);
		expect(Array.from(tensor.data)).toEqual([
			(1 - 2) / column.scale,
			(3 - 2) / column.scale,
			0
		]);
		const constant = fit([[5], [5], [5]], [numeric('c')], true).preprocessor.toJSON()
			.columns[0]!;
		expect(constant).toMatchObject({
			kind: 'numeric',
			name: 'c',
			imputation: { value: 5 },
			offset: 5,
			scale: 1
		});
		// Standardisation is off by default and then stores scale one.
		const plain = fit([[1], [3]], [numeric('x')]).preprocessor;

		expect(plain.toJSON().columns[0]).toMatchObject({
			kind: 'numeric',
			name: 'x',
			imputation: { value: 2 },
			scaling: 'none',
			offset: 0,
			scale: 1
		});
		expect(Array.from(plain.transform([[10]]).data)).toEqual([10]);
	});

	it('fills an entirely missing validation column with the training value', () => {
		const { preprocessor } = fit(
			[
				[1, 'a'],
				[3, 'a'],
				[5, 'b']
			],
			[numeric('x'), categorical('c')]
		);
		const result = preprocessor.transform([
			[null, null],
			[Number.NaN, 'zzz']
		]);
		// mean 3, mode 'a', categories a,b => rows [3, 1, 0] and [3, 0, 0].
		expect(Array.from(result.data)).toEqual([3, 1, 0, 3, 0, 0]);
		expect(result.shape).toEqual([2, 3]);
	});

	it('chooses the mode by the total order on ties, fills missing and zeroes unseen categories', () => {
		const rows: TabularRows = [['b'], ['a'], ['b'], ['a'], [null]];
		const { preprocessor } = fit(rows, [categorical('c')]);
		const state = preprocessor.toJSON().columns[0]!;
		if (state.kind !== 'categorical') throw new Error('Expected a categorical column.');
		expect(state.encoding.kind === 'one-hot' && state.encoding.categories).toEqual(['a', 'b']);
		expect(state.imputation.value).toBe('a');
		// Booleans precede numbers, which precede strings.
		const mixed = fit(
			[[2], [true], ['2'], [true], [2]],
			[categorical('c')]
		).preprocessor.toJSON().columns[0]!;
		if (mixed.kind !== 'categorical') throw new Error('Expected a categorical column.');
		expect(mixed.encoding.kind === 'one-hot' && mixed.encoding.categories).toEqual([
			true,
			2,
			'2'
		]);
		expect(mixed.imputation.value).toBe(true);
		const tie = fit([[2], [true]], [categorical('c')]).preprocessor.toJSON().columns[0]!;
		if (tie.kind !== 'categorical') throw new Error('Expected a categorical column.');
		expect(tie.imputation.value).toBe(true);
		const standardised = fit(
			[
				[1, 'b'],
				[3, 'a'],
				[5, 'a']
			],
			[numeric('x'), categorical('c')],
			true
		).preprocessor;
		const out = standardised.transform([
			[3, null],
			[3, 'unseen'],
			[3, 'b']
		]);
		const indicators = [1, 2];
		const values = Array.from(out.data);
		expect([values[1], values[2]]).toEqual([1, 0]);
		expect([values[4], values[5]]).toEqual([0, 0]);
		expect([values[7], values[8]]).toEqual([0, 1]);
		for (const row of [0, 1, 2])
			for (const offset of indicators) expect([0, 1]).toContain(values[row * 3 + offset]);
	});

	it('is unaffected by code order and unused dictionary entries and decodes names unambiguously', () => {
		const rows: TabularRows = [
			[true, 1],
			['true', 2],
			[2, 3],
			['2', 4],
			[true, 5]
		];
		const labels: ClassificationLabel[] = [true, 'true', 2, '2'];
		const base = fit(rows, [categorical('k', labels), numeric('v')]);
		const shuffled = fit(rows, [
			categorical('k', ['2', 2, 'true', true, 'unused', 99]),
			numeric('v')
		]);
		expect(shuffled.preprocessor.toJSON()).toEqual(base.preprocessor.toJSON());
		expect(shuffled.preprocessor.featureNamesOut).toEqual(base.preprocessor.featureNamesOut);
		const encodedBase = encodeTabularFeatures(rows, [categorical('k', labels), numeric('v')]);
		const encodedShuffled = encodeTabularFeatures(rows, [
			categorical('k', ['2', 2, 'true', true, 'unused', 99]),
			numeric('v')
		]);
		const a = new Float64Array(rows.length * base.preprocessor.featureNamesOut.length);
		const b = new Float64Array(a.length);
		base.preprocessor.transformCoded(encodedBase.features, rows.length, encodedBase.columns, a);
		shuffled.preprocessor.transformCoded(
			encodedShuffled.features,
			rows.length,
			encodedShuffled.columns,
			b
		);
		expect(Array.from(b)).toEqual(Array.from(a));
		// Names decode to the exact source column and category type.
		const decoded = base.preprocessor.featureNamesOut.map(
			(name) => JSON.parse(name) as unknown[]
		);
		expect(decoded).toEqual([['k', true], ['k', 2], ['k', '2'], ['k', 'true'], ['v']]);
		const odd = fit([['a","b'], ['x']], [categorical('he said "hi", ok')]).preprocessor
			.featureNamesOut;
		expect(odd.map((name) => JSON.parse(name))).toEqual([
			['he said "hi", ok', 'a","b'],
			['he said "hi", ok', 'x']
		]);
		// Example from the contract.
		const documented = fit(
			[
				[1, 'red'],
				[2, 'blue'],
				[3, 'red']
			],
			[numeric('age'), categorical('colour')]
		).preprocessor.featureNamesOut;
		expect(documented).toEqual(['["age"]', '["colour","blue"]', '["colour","red"]']);
		// Negative zero is the same category as zero.
		const zeros = fit([[0], [-0], [1]], [categorical('z')]).preprocessor.toJSON().columns[0]!;
		if (zeros.kind !== 'categorical') throw new Error('Expected categorical.');
		expect(zeros.encoding.kind === 'one-hot' && zeros.encoding.categories).toEqual([0, 1]);
	});

	it('rejects fit-time schema problems, unknown categories, bad codes and fully missing columns', () => {
		const columns = [numeric('x'), categorical('c', ['a', 'b'])];
		const run = (codes: number[], rowCount: number, context?: string) =>
			fitTabularPreprocessor(Float64Array.from(codes), rowCount, { columns }, context);
		expectCode(() => run([1, 0], 2), 'invalid-request');
		expectCode(() => run([Number.NaN, 0, Number.NaN, 1], 2), 'invalid-request');
		expectCode(() => run([1, Number.NaN, 2, Number.NaN], 2), 'invalid-request');
		expectCode(() => run([1, -1], 1), 'invalid-request');
		expectCode(() => run([1, 2], 1), 'invalid-request');
		expectCode(() => run([1, 0.5], 1), 'invalid-request');
		expectCode(() => run([Number.POSITIVE_INFINITY, 0], 1), 'invalid-request');
		expectCode(
			() => fitTabularPreprocessor(new Float64Array(2), 1, { columns: [] }),
			'invalid-request'
		);
		expectCode(
			() =>
				fitTabularPreprocessor(new Float64Array(2), 1, {
					columns: [numeric('x'), numeric('x')]
				}),
			'invalid-request'
		);
		expectCode(
			() =>
				fitTabularPreprocessor(new Float64Array(2), 1, {
					columns: [numeric('x'), { name: 'c', kind: 'categorical' } as never]
				}),
			'invalid-request'
		);
		try {
			run([Number.NaN, 0, Number.NaN, 1], 2, 'inner fold 3');
		} catch (error) {
			expect((error as Error).message).toContain('"x"');
			expect((error as Error).message).toContain('inner fold 3');
		}
	});
});

describe('numeric statistics for representable extremes', () => {
	const stats = (values: number[], standardize: boolean) => {
		const state = fit(
			values.map((value) => [value]),
			[numeric('x')],
			standardize
		).preprocessor.toJSON().columns[0]!;
		if (state.kind !== 'numeric') throw new Error('Expected numeric.');
		return state;
	};

	it('fits [1e200, -1e200] without an intermediate overflow', () => {
		const unscaled = stats([1e200, -1e200], false);
		expect(unscaled.imputation.value).toBe(0);
		expect(unscaled.scale).toBe(1);
		const scaled = stats([1e200, -1e200], true);
		expect(scaled.imputation.value).toBe(0);
		expect(Math.abs(scaled.scale / 1e200 - 1)).toBeLessThan(1e-12);
		// The population standard deviation of the largest finite pair is itself representable.
		const widest = stats([Number.MAX_VALUE, -Number.MAX_VALUE], true);
		expect(widest.imputation.value).toBe(0);
		expect(widest.scale).toBe(Number.MAX_VALUE);
		// Missing cells still count as imputed rows in the population divisor.
		const withMissing = fit([[1e200], [-1e200], [null]], [numeric('x')], true).preprocessor;
		const state = withMissing.toJSON().columns[0]!;
		if (state.kind !== 'numeric') throw new Error('Expected numeric.');
		expect(state.imputation.value).toBe(0);
		expect(Math.abs(state.scale / (1e200 * Math.sqrt(2 / 3)) - 1)).toBeLessThan(1e-12);
	});

	it('keeps ordinary fits identical and still fails the overflowing transforms', () => {
		const ordinary = stats([0, 1], true);
		expect(ordinary.imputation.value).toBe(0.5);
		expect(ordinary.scale).toBe(0.5);
		const { preprocessor } = fit([[0], [1]], [numeric('x')], true);
		expectCode(() => preprocessor.transform([[Number.MAX_VALUE]]), 'numerical-failure');
		expectCode(() => preprocessor.transform([[-Number.MAX_VALUE]]), 'numerical-failure');
	});
});

describe('portable state and the fitted transformer', () => {
	function fitted() {
		return fit(
			[
				[1, 'blue', 'x'],
				[3, 'red', 'y'],
				[null, 'blue', 'x']
			],
			[numeric('age'), categorical('colour'), categorical('size')],
			true
		).preprocessor;
	}

	it('round-trips through JSON without source rows and transforms identically', () => {
		const original = fitted();
		const restored = FittedTabularPreprocessor.fromJSON(
			JSON.parse(JSON.stringify(original.toJSON()))
		);
		expect(restored.toJSON()).toEqual(original.toJSON());
		expect(restored.featureNamesOut).toEqual(original.featureNamesOut);
		const rows: TabularRows = [
			[2, 'blue', 'y'],
			[null, 'green', null],
			[Number.NaN, 'red', 'zzz']
		];
		expect(Array.from(restored.transform(rows).data)).toEqual(
			Array.from(original.transform(rows).data)
		);
		const cloned = FittedTabularPreprocessor.fromJSON(structuredClone(original.toJSON()));
		expect(Array.from(cloned.transform(rows).data)).toEqual(
			Array.from(original.transform(rows).data)
		);
	});

	it('shares no storage with snapshots, parsed input or returned tensors', () => {
		const original = fitted();
		const snapshot = original.toJSON() as unknown as {
			columns: { imputation: { value: unknown }; encoding: { categories: unknown[] } }[];
		};
		const input = JSON.parse(JSON.stringify(snapshot)) as typeof snapshot;
		const restored = FittedTabularPreprocessor.fromJSON(input);
		const before = JSON.stringify(restored.toJSON());
		const names = [...restored.featureNamesOut];
		input.columns[0]!.imputation.value = 999;
		input.columns[1]!.encoding.categories.push('zzz');
		snapshot.columns[0]!.imputation.value = -5;
		const fresh = restored.toJSON() as unknown as typeof snapshot;
		fresh.columns[1]!.encoding.categories.length = 0;
		expect(JSON.stringify(restored.toJSON())).toBe(before);
		expect([...restored.featureNamesOut]).toEqual(names);
		expect(JSON.stringify(original.toJSON())).toBe(before);
		const one = restored.transform([[1, 'blue', 'x']]);
		const two = restored.transform([[1, 'blue', 'x']]);
		expect(one.data).not.toBe(two.data);
		one.data[0] = 123;
		expect(two.data[0]).not.toBe(123);
		expect(Object.isFrozen(restored.featureNamesOut)).toBe(true);
	});

	it('rejects malformed and unsupported state with invalid-request', () => {
		const good = JSON.parse(JSON.stringify(fitted().toJSON())) as {
			version: number;
			columns: Record<string, unknown>[];
		};
		const mutate = (change: (state: typeof good) => void) => {
			const copy = structuredClone(good);
			change(copy);
			return () => FittedTabularPreprocessor.fromJSON(copy);
		};
		const attempts = [
			() => FittedTabularPreprocessor.fromJSON(null),
			() => FittedTabularPreprocessor.fromJSON({}),
			mutate((s) => {
				s.version = 0;
			}),
			mutate((s) => {
				s.version = 3;
			}),
			mutate((s) => {
				s.columns = [];
			}),
			mutate((s) => {
				s.columns[0]!.imputation = { strategy: 'mean', value: NaN };
			}),
			mutate((s) => {
				s.columns[0]!.scale = 0;
			}),
			mutate((s) => {
				s.columns[0]!.offset = Infinity;
			}),
			mutate((s) => {
				s.columns[0]!.scaling = 'bogus';
			}),
			mutate((s) => {
				s.columns[1]!.name = '';
			}),
			mutate((s) => {
				s.columns[1]!.name = 'age';
			}),
			mutate((s) => {
				s.columns[1]!.kind = 'other';
			}),
			mutate((s) => {
				s.columns[1]!.encoding = {
					kind: 'one-hot',
					categories: ['red', 'blue'],
					infrequent: [],
					unknown: 'ignore'
				};
			}),
			mutate((s) => {
				s.columns[1]!.encoding = {
					kind: 'one-hot',
					categories: ['blue'],
					infrequent: ['blue'],
					unknown: 'ignore'
				};
			}),
			mutate((s) => {
				s.columns[1]!.imputation = { strategy: 'most-frequent', value: 'absent' };
			})
		];
		for (const attempt of attempts) expectCode(attempt, 'invalid-request');
		expect(() => FittedTabularPreprocessor.fromJSON(good)).not.toThrow();
	});

	it('rejects overflowing transformed features and raw infinity, and stays reusable', () => {
		const { encoded, preprocessor } = fit([[0], [1]], [numeric('x')], true);
		const state = preprocessor.toJSON().columns[0]!;
		if (state.kind !== 'numeric') throw new Error('Expected numeric.');
		expect(state.imputation.value).toBe(0.5);
		expect(state.scale).toBe(0.5);
		const restored = FittedTabularPreprocessor.fromJSON(preprocessor.toJSON());
		for (const instance of [preprocessor, restored]) {
			expect(Array.from(instance.transform([[1]]).data)).toEqual([1]);
			expectCode(() => instance.transform([[Number.MAX_VALUE]]), 'numerical-failure');
			expectCode(() => instance.transform([[-Number.MAX_VALUE]]), 'numerical-failure');
			expectCode(() => instance.transform([[Number.POSITIVE_INFINITY]]), 'invalid-request');
			const output = new Float64Array(1);
			expectCode(
				() =>
					instance.transformCoded(
						Float64Array.of(Number.MAX_VALUE),
						1,
						encoded.columns,
						output,
						'outer fold 2'
					),
				'numerical-failure'
			);
			try {
				instance.transformCoded(
					Float64Array.of(Number.MAX_VALUE),
					1,
					encoded.columns,
					output,
					'outer fold 2'
				);
			} catch (error) {
				expect((error as Error).message).toContain('"x"');
				expect((error as Error).message).toContain('outer fold 2');
			}
			expectCode(
				() =>
					instance.transformCoded(
						Float64Array.of(Number.POSITIVE_INFINITY),
						1,
						encoded.columns,
						output
					),
				'invalid-request'
			);
			// The fitted state survives a failed transform.
			expect(Array.from(instance.transform([[1], [0]]).data)).toEqual([1, -1]);
		}
		const unscaled = fit([[0], [1]], [numeric('x')], false).preprocessor;
		expect(Array.from(unscaled.transform([[Number.MAX_VALUE]]).data)).toEqual([
			Number.MAX_VALUE
		]);
	});

	it('validates ragged rows, wrong cell types and mismatched coded layouts at transform time', () => {
		const instance = fitted();
		expectCode(() => instance.transform([[1, 'blue']] as never), 'invalid-request');
		expectCode(() => instance.transform([[1, 'blue', 'x', 2]] as never), 'invalid-request');
		expectCode(() => instance.transform([['1', 'blue', 'x']] as never), 'invalid-request');
		expectCode(() => instance.transform([[1, {}, 'x']] as never), 'invalid-request');
		expectCode(() => instance.transform('rows' as never), 'invalid-request');
		const columns = [
			numeric('age'),
			categorical('colour', ['blue', 'red', 'green']),
			categorical('size', ['x', 'y'])
		] as never;
		const width = instance.featureNamesOut.length;
		expectCode(
			() =>
				instance.transformCoded(
					new Float64Array(3),
					2,
					columns,
					new Float64Array(2 * width)
				),
			'invalid-request'
		);
		expectCode(
			() => instance.transformCoded(new Float64Array(3), 1, columns, new Float64Array(1)),
			'invalid-request'
		);
		expectCode(
			() =>
				instance.transformCoded(
					Float64Array.of(1, 7, 0),
					1,
					columns,
					new Float64Array(width)
				),
			'invalid-request'
		);
		expectCode(
			() =>
				instance.transformCoded(
					Float64Array.of(1, 0.5, 0),
					1,
					columns,
					new Float64Array(width)
				),
			'invalid-request'
		);
		expectCode(
			() =>
				instance.transformCoded(
					new Float64Array(3),
					1,
					[numeric('other'), ...(columns as never[]).slice(1)] as never,
					new Float64Array(width)
				),
			'invalid-request'
		);
		// A valid code that the fit never saw (green) and the unknown sentinel both give zero blocks.
		const out = new Float64Array(width);
		instance.transformCoded(Float64Array.of(2, 2, -1), 1, columns, out);
		expect(Array.from(out).slice(1)).toEqual([0, 0, 0, 0]);
		expect(instance.transform([]).shape).toEqual([0, width]);
	});
});
