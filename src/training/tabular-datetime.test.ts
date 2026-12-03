import { describe, expect, it } from 'bun:test';
import { TrainingError } from './errors';
import { validateMetadata } from './training-engine';
import {
	calendarParts,
	clampDatetimeMean,
	createDatetimeContext,
	datetimeValue,
	setDatetimeMemoTestOptions
} from './tabular-datetime';
import {
	assertTabularOptions,
	encodeTabularFeatures,
	FittedTabularPreprocessor,
	fitTabularPreprocessor,
	resolveTabularOptions
} from './tabular-preprocessing';

const columns = [{ name: 'when', kind: 'datetime' }] as const;
function validateBoth(options: unknown): void {
	assertTabularOptions(options, 1);
	validateMetadata({
		algorithm: 'pca',
		data: { sampleCount: 2, featureCount: 1, targetCount: 0 },
		preprocessing: options
	} as never);
}
function invalidBoth(options: unknown): void {
	for (const run of [
		() => assertTabularOptions(options, 1),
		() =>
			validateMetadata({
				algorithm: 'pca',
				data: { sampleCount: 2, featureCount: 1, targetCount: 0 },
				preprocessing: options
			} as never)
	]) {
		try {
			run();
			throw new Error('Expected rejection');
		} catch (error) {
			expect(error).toBeInstanceOf(TrainingError);
			expect((error as TrainingError).code).toBe('invalid-request');
		}
	}
}

describe('datetime transport and options', () => {
	it('rejects invalid options through both metadata paths', () => {
		const invalid = [
			null,
			[],
			'x',
			{ features: [] },
			{ features: ['year', 'year'] },
			{ features: ['bad'] },
			{ timeZone: 'Mars/Olympus' },
			{ timeZone: '+05:30' },
			{ timeZone: '' },
			{ timeZone: 5 },
			{ weekendDays: [] },
			{ weekendDays: [1, 1] },
			{ weekendDays: [0] },
			{ weekendDays: [1.5] },
			{ imputation: null },
			{ imputation: [] },
			{ imputation: { strategy: 'bad' } },
			{ imputation: { strategy: 'constant' } },
			{ imputation: { strategy: 'constant', fillValue: Infinity } },
			{ imputation: { strategy: 'constant', fillValue: -62135510400001 } },
			{ imputation: { strategy: 'constant', fillValue: 253402214400000 } },
			{ missingIndicator: 1 },
			{ scaling: 'bad' }
		];
		for (const datetime of invalid) invalidBoth({ columns, datetime });
		for (const value of invalid.filter(
			(x) => x !== null && !Array.isArray(x) && typeof x === 'object'
		))
			invalidBoth({ columns, columnOptions: { when: { kind: 'datetime', ...value } } });
		invalidBoth({ columns, columnOptions: { when: [] } });
		for (const imputation of [null, []])
			invalidBoth({ columns, columnOptions: { when: { kind: 'datetime', imputation } } });
		invalidBoth({ columns, columnOptions: { when: { kind: 'numeric' } } });
		invalidBoth({
			columns: [{ name: 'when', kind: 'numeric' }],
			columnOptions: { when: { kind: 'datetime' } }
		});
		invalidBoth({
			columns: [{ name: 'x', kind: 'numeric' }],
			datetime: { timeZone: 'Mars/Olympus' }
		});
	});
	it('packs datetime cells, preserving bounds and returned schemas', () => {
		const schema = [
			{ name: 'x', kind: 'numeric' },
			{ name: 'when', kind: 'datetime' },
			{ name: 'c', kind: 'categorical' }
		] as const;
		const result = encodeTabularFeatures(
			[
				[1, -62135510400000, 'a'],
				[2, 253402214399999, 'b'],
				[3, null, null],
				[4, NaN, 'a']
			],
			schema
		);
		expect(result.columns).toStrictEqual([
			{ name: 'x', kind: 'numeric' },
			{ name: 'when', kind: 'datetime' },
			{ name: 'c', kind: 'categorical', categories: ['a', 'b'] }
		]);
		expect(result.features[1]).toBe(-62135510400000);
		expect(result.features[4]).toBe(253402214399999);
		expect(Number.isNaN(result.features[7]!)).toBe(true);
		expect(Number.isNaN(result.features[10]!)).toBe(true);
		assertTabularOptions({ columns: result.columns }, 3);
		validateMetadata({
			algorithm: 'pca',
			data: { sampleCount: 2, featureCount: 3, targetCount: 0 },
			preprocessing: { columns: result.columns }
		} as never);
		for (const value of [
			Infinity,
			-Infinity,
			'x',
			true,
			new Date(),
			-62135510400001,
			253402214400000
		])
			expect(() => encodeTabularFeatures([[value]] as never, columns)).toThrow(TrainingError);
	});
	it('merges own options while ignoring inherited and non-enumerable entries', () => {
		const options = {
			columns,
			datetime: { timeZone: 'America/New_York', weekendDays: [5] },
			columnOptions: { when: { kind: 'datetime', features: ['year'] } }
		};
		validateBoth(options);
		expect(resolveTabularOptions(options)[0]).toMatchObject({
			features: ['year'],
			timeZone: 'America/New_York',
			weekendDays: [5]
		});
		for (const columnOptions of [
			Object.create({ when: { kind: 'datetime', timeZone: 'Mars/Olympus' } }),
			Object.defineProperty({}, 'when', {
				value: { kind: 'datetime', timeZone: 'Mars/Olympus' },
				enumerable: false
			})
		]) {
			const value = {
				columns,
				columnOptions,
				datetime: Object.create({ timeZone: 'Asia/Kolkata' })
			};
			validateBoth(value);
			expect(resolveTabularOptions(value)[0]).toMatchObject({ timeZone: 'UTC' });
		}
		const constructor = {
			columns: [{ name: 'constructor', kind: 'datetime' }],
			columnOptions: {},
			datetime: { timeZone: 'UTC' }
		};
		validateBoth(constructor);
		expect(resolveTabularOptions(constructor)[0]).toMatchObject({ timeZone: 'UTC' });
		expect(
			fitTabularPreprocessor(new Float64Array([0]), 1, { columns }).featureNamesOut.length
		).toBe(5);
	});
});

describe('datetime expansion', () => {
	it('calculates the reference calendar in UTC and named zones', () => {
		const cases: [number, string, number, number, number, number, number][] = [
			[1772953199999, 'America/New_York', 2026, 3, 8, 7, 1],
			[1772953200000, 'America/New_York', 2026, 3, 8, 7, 3],
			[1793511000000, 'America/New_York', 2026, 11, 1, 7, 1],
			[1793514600000, 'America/New_York', 2026, 11, 1, 7, 1],
			[1767223800000, 'UTC', 2025, 12, 31, 3, 23],
			[1767223800000, 'Pacific/Auckland', 2026, 1, 1, 4, 12],
			[1709208000000, 'UTC', 2024, 2, 29, 4, 12],
			[1767293100000, 'Asia/Kolkata', 2026, 1, 2, 5, 0],
			[-14830516800000, 'America/New_York', 1500, 1, 15, 1, 7],
			[-0.5, 'UTC', 1969, 12, 31, 3, 23]
		];
		for (const [instant, zone, year, month, day, weekday, hour] of cases)
			expect(calendarParts(instant, createDatetimeContext(zone))).toEqual({
				year,
				month,
				day,
				weekday,
				hour
			});
		expect(datetimeValue('elapsed-days', -0.5, -1, [6, 7], createDatetimeContext('UTC'))).toBe(
			0.5 / 86400000
		);
	});
	it('produces the documented example, round trips, and preserves missing indicators', () => {
		const rows = [[1704067200000], [1709208000000], [null]];
		const encoded = encodeTabularFeatures(rows, columns);
		const fitted = fitTabularPreprocessor(encoded.features, rows.length, {
			columns: encoded.columns,
			datetime: { missingIndicator: true }
		});
		expect(fitted.featureNamesOut).toEqual(
			['month-sin', 'month-cos', 'day-of-week-sin', 'day-of-week-cos', 'elapsed-days']
				.map((output) => JSON.stringify(['when', { datetime: output }]))
				.concat(JSON.stringify(['when', { missing: true }]))
		);
		expect(fitted.outputColumns.map((column) => column.role)).toEqual([
			'datetime',
			'datetime',
			'datetime',
			'datetime',
			'datetime',
			'missing-indicator'
		]);
		const output = new Float64Array(18);
		fitted.transformCoded(encoded.features, 3, encoded.columns, output);
		expect([...output.slice(0, 6)]).toEqual([0, 1, 0, 1, 0, 0]);
		expect(output[6]).toBeCloseTo(0.5, 12);
		expect(output[10]).toBe(59.5);
		expect(output[16]).toBe(29.75);
		expect(output[17]).toBe(1);
		const restored = FittedTabularPreprocessor.fromJSON(
			JSON.parse(JSON.stringify(fitted.toJSON()))
		);
		const again = new Float64Array(18);
		restored.transformCoded(encoded.features, 3, encoded.columns, again);
		expect([...again]).toEqual([...output]);
		expect([...fitted.transform(rows).data]).toEqual([...output]);
		const snapshot = fitted.toJSON();
		if (snapshot.version !== 2 || snapshot.columns[0]?.kind !== 'datetime')
			throw new Error('Expected datetime state');
		const copied = FittedTabularPreprocessor.fromJSON(snapshot);
		(snapshot.columns[0].weekendDays as number[]).push(1);
		expect(copied.toJSON()).not.toEqual(snapshot);
	});
	it('sorts feature outputs and fits scalar statistics independently', () => {
		const codes = new Float64Array([Date.UTC(2024, 1, 28), Date.UTC(2024, 2, 1)]);
		const fitted = fitTabularPreprocessor(codes, 2, {
			columns,
			datetime: { features: ['is-weekend', 'elapsed-days', 'year'], scaling: 'min-max' }
		});
		expect(
			fitted.outputColumns.map((c) => (c.role === 'datetime' ? c.output : c.role))
		).toEqual(['year', 'elapsed-days', 'is-weekend']);
		const output = new Float64Array(6);
		fitted.transformCoded(codes, 2, columns, output);
		expect([...output]).toEqual([0, 0, 0, 0, 1, 0]);
		const standard = fitTabularPreprocessor(codes, 2, {
			columns,
			datetime: { features: ['year', 'elapsed-days', 'month-cyclical'], scaling: 'standard' }
		});
		const scaled = new Float64Array(8);
		standard.transformCoded(codes, 2, columns, scaled);
		expect(scaled[0]).toBe(0);
		expect(scaled[3]).toBe(-1);
		expect(scaled[4]).toBe(0);
		expect(scaled[7]).toBe(1);
		expect(scaled[1]).toBeCloseTo(Math.sin((2 * Math.PI) / 12), 12);
		const plain = fitTabularPreprocessor(codes, 2, {
			columns,
			datetime: { features: ['elapsed-days'] }
		});
		const elapsed = new Float64Array(2);
		plain.transformCoded(codes, 2, columns, elapsed);
		expect([...elapsed]).toEqual([0, 2]);
	});
	it('handles cyclic values, weekends, imputation and range boundaries', () => {
		const context = createDatetimeContext('UTC');
		for (const date of Array.from({ length: 366 }, (_, i) => Date.UTC(2024, 0, 1 + i)))
			for (const [sin, cos] of [
				['month-sin', 'month-cos'],
				['day-of-week-sin', 'day-of-week-cos'],
				['hour-sin', 'hour-cos']
			] as const) {
				const s = datetimeValue(sin, date, null, [6, 7], context),
					c = datetimeValue(cos, date, null, [6, 7], context);
				expect(Math.abs(s * s + c * c - 1)).toBeLessThanOrEqual(4 * Number.EPSILON);
			}
		for (let hour = 0; hour < 24; hour++) {
			const date = Date.UTC(2024, 0, 1, hour);
			const s = datetimeValue('hour-sin', date, null, [6, 7], context),
				c = datetimeValue('hour-cos', date, null, [6, 7], context);
			expect(Math.abs(s * s + c * c - 1)).toBeLessThanOrEqual(4 * Number.EPSILON);
		}
		expect(datetimeValue('is-weekend', Date.UTC(2024, 0, 5), null, [5, 6], context)).toBe(1);
		expect(datetimeValue('is-weekend', Date.UTC(2024, 0, 6), null, [5, 6], context)).toBe(1);
		expect(datetimeValue('is-weekend', Date.UTC(2024, 0, 7), null, [5, 6], context)).toBe(0);
		expect(datetimeValue('is-weekend', 1767223800000, null, [6, 7], context)).toBe(0);
		const auckland = createDatetimeContext('Pacific/Auckland');
		expect(datetimeValue('is-weekend', 1767223800000, null, [6, 7], auckland)).toBe(0);
		expect(datetimeValue('is-weekend', Date.UTC(2024, 0, 6, 23, 30), null, [7], auckland)).toBe(
			1
		);
		for (const strategy of ['median', 'mean', 'most-frequent'] as const) {
			const fit = fitTabularPreprocessor(new Float64Array([0, 86400000, NaN]), 3, {
				columns,
				datetime: { imputation: { strategy }, features: ['elapsed-days'] }
			});
			const state = fit.toJSON();
			expect(
				state.version === 2 &&
					state.columns[0]?.kind === 'datetime' &&
					state.columns[0].imputation.value
			).toBe(strategy === 'mean' || strategy === 'median' ? 43200000 : 0);
			expect(() =>
				fitTabularPreprocessor(new Float64Array([NaN]), 1, {
					columns,
					datetime: { imputation: { strategy } }
				})
			).toThrow(TrainingError);
		}
		expect(clampDatetimeMean(253402214399999.03125)).toBe(253402214399999);
		expect(clampDatetimeMean(-62135510400000.0078125)).toBe(-62135510400000);
	});
	it('rejects malformed snapshots and keeps contexts bounded and call-local', () => {
		const fitted = fitTabularPreprocessor(new Float64Array([0, 86400000]), 2, { columns });
		const state = fitted.toJSON();
		if (state.version !== 2 || state.columns[0]?.kind !== 'datetime')
			throw new Error('Expected datetime state');
		const original = state.columns[0];
		expect(original.scalers).toHaveLength(1);
		try {
			FittedTabularPreprocessor.fromJSON({
				version: 2,
				columns: [{ ...original, scalers: new Array(1) }]
			});
			throw new Error('Expected sparse scalers to be rejected');
		} catch (error) {
			expect(error).toBeInstanceOf(TrainingError);
			expect((error as TrainingError).code).toBe('invalid-request');
		}
		expect(() =>
			FittedTabularPreprocessor.fromJSON({
				version: 2,
				columns: [{ ...original, timeZone: 'Mars/Olympus' }]
			})
		).toThrow('Mars/Olympus');
		expect(() =>
			FittedTabularPreprocessor.fromJSON({
				version: 2,
				columns: [{ ...original, timeZone: 'Mars/Olympus' }]
			})
		).toThrow('when');
		for (const change of [
			{ timeZone: 'Mars/Olympus' },
			{ weekendDays: [7, 6] },
			{ weekendDays: [6, 6] },
			{ features: ['elapsed-days', 'year'] },
			{ features: ['year', 'year'] },
			{ reference: null },
			{ scalers: [] },
			{ scalers: [{ output: 'year', offset: 0, scale: 1 }] },
			{ scalers: [{ output: 'elapsed-days', offset: Infinity, scale: 1 }] },
			{ imputation: { strategy: 'constant', value: Infinity } }
		])
			expect(() =>
				FittedTabularPreprocessor.fromJSON({
					version: 2,
					columns: [{ ...original, ...change }]
				})
			).toThrow(TrainingError);
		const sizes: number[][] = [];
		try {
			setDatetimeMemoTestOptions(1, (observed) => sizes.push([...observed]));
			const first = new Float64Array(10),
				second = new Float64Array(10);
			fitted.transformCoded(new Float64Array([0, 86400000]), 2, columns, first);
			fitted.transformCoded(new Float64Array([0, 86400000]), 2, columns, second);
			expect([...first]).toEqual([...second]);
			expect(sizes.every((entries) => entries.every((size) => size <= 1))).toBe(true);
		} finally {
			setDatetimeMemoTestOptions();
		}
	});
	it('uses per-fit references, imputed instants and scalar scaling', () => {
		const values = new Float64Array([Date.UTC(2023, 0, 1), Date.UTC(2025, 0, 1), NaN]);
		const constant = Date.UTC(2022, 0, 1);
		const fit = fitTabularPreprocessor(values, 3, {
			columns,
			datetime: {
				features: ['year', 'elapsed-days'],
				imputation: { strategy: 'constant', fillValue: constant },
				scaling: 'standard',
				missingIndicator: true
			}
		});
		const state = fit.toJSON();
		if (state.version !== 2 || state.columns[0]?.kind !== 'datetime')
			throw new Error('Expected datetime state');
		expect(state.columns[0].reference).toBe(constant);
		expect(state.columns[0].scalers[0]?.offset).toBeCloseTo(2023.3333333333333, 10);
		expect(state.columns[0].scalers[0]?.scale).toBeCloseTo(Math.sqrt(14 / 9), 10);
		const once = fitTabularPreprocessor(new Float64Array([NaN]), 1, {
			columns,
			datetime: {
				features: ['year', 'elapsed-days'],
				imputation: { strategy: 'constant', fillValue: constant },
				scaling: 'standard'
			}
		}).toJSON();
		if (once.version !== 2 || once.columns[0]?.kind !== 'datetime')
			throw new Error('Expected datetime state');
		expect(once.columns[0].scalers.map((scaler) => scaler.scale)).toEqual([1, 1]);
		const fromRows = fit.transform([[null], [NaN], [values[0]!]]);
		const coded = new Float64Array(9);
		fit.transformCoded(new Float64Array([NaN, NaN, values[0]!]), 3, columns, coded);
		expect([...fromRows.data]).toEqual([...coded]);
		expect(coded[2]).toBe(1);
		for (const bad of [
			Infinity,
			-Infinity,
			DATETIME_TEST_MIN - 1,
			DATETIME_TEST_MAX + 1,
			'x',
			true,
			new Date()
		])
			expect(() => fit.transform([[bad]] as never)).toThrow(
				'datetime cells must be finite epoch milliseconds in range, null or NaN'
			);
		for (const bad of [Infinity, -Infinity, DATETIME_TEST_MIN - 1, DATETIME_TEST_MAX + 1])
			expect(() =>
				fit.transformCoded(
					new Float64Array([bad]),
					1,
					columns,
					new Float64Array(3),
					'fold 2'
				)
			).toThrow('fold 2');
		const prefix = new Float64Array([1000, 2000, -1000]);
		const altered = new Float64Array([1000, 2000, 3000]);
		const first = fitTabularPreprocessor(prefix.subarray(0, 2), 2, {
			columns,
			datetime: { features: ['elapsed-days'] }
		});
		const second = fitTabularPreprocessor(altered.subarray(0, 2), 2, {
			columns,
			datetime: { features: ['elapsed-days'] }
		});
		expect(first.toJSON()).toEqual(second.toJSON());
		const output = new Float64Array(3);
		first.transformCoded(prefix, 3, columns, output);
		expect(output[2]).toBeLessThan(0);
	});
	it('clamps fitted means, and uses independent bounded contexts for multiple columns', () => {
		for (const bound of [DATETIME_TEST_MIN, DATETIME_TEST_MAX]) {
			const values = new Float64Array(38).fill(bound);
			values[37] = NaN;
			const fit = fitTabularPreprocessor(values, 38, {
				columns,
				datetime: { imputation: { strategy: 'mean' } }
			});
			const state = fit.toJSON();
			if (state.version !== 2 || state.columns[0]?.kind !== 'datetime')
				throw new Error('Expected datetime state');
			expect(state.columns[0].imputation.value).toBe(bound);
			expect(FittedTabularPreprocessor.fromJSON(state).toJSON()).toEqual(state);
		}
		const two = [
			{ name: 'a', kind: 'datetime' },
			{ name: 'b', kind: 'datetime' }
		] as const;
		const values = new Float64Array([0, 1000, 1000, 2000, 0, 1000]);
		const fit = fitTabularPreprocessor(values, 3, { columns: two });
		const first = new Float64Array(30),
			second = new Float64Array(30),
			observed: number[][] = [];
		try {
			setDatetimeMemoTestOptions(1, (entries) => observed.push([...entries]));
			fit.transformCoded(values, 3, two, first);
			fit.transformCoded(values, 3, two, second);
			expect(observed).toEqual([
				[1, 1],
				[1, 1]
			]);
			expect([...first]).toEqual([...second]);
		} finally {
			setDatetimeMemoTestOptions();
		}
		const fresh = new Float64Array(30);
		fit.transformCoded(values, 3, two, fresh);
		expect([...fresh]).toEqual([...first]);
		expect(() =>
			fit.transformCoded(values, 3, two, fresh, undefined, () => {
				throw new Error('allocation');
			})
		).toThrow('allocation');
	});
});

const DATETIME_TEST_MIN = -62135510400000;
const DATETIME_TEST_MAX = 253402214399999;
