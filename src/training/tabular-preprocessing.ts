import { array, reshape } from 'numpy-ts/core';
import { compareClassificationLabels } from '../metrics/labels';
import type { ClassificationLabel, NumericTensor } from '../types';
import { TrainingError } from './errors';
import {
	DATETIME_MIN,
	DATETIME_MAX,
	DATETIME_FEATURES,
	validateTimeZone,
	createDatetimeContext,
	datetimeOutputs,
	datetimeValue,
	clampDatetimeMean,
	reportDatetimeMemos,
	type DatetimeContext
} from './tabular-datetime';

/** One source column of raw tabular data, with its transport dictionary when categorical. */
export type TabularColumn =
	| { readonly name: string; readonly kind: 'numeric' }
	| { readonly name: string; readonly kind: 'datetime' }
	| {
			readonly name: string;
			readonly kind: 'categorical';
			/** Transport dictionary: the position of a label is its numeric code. */
			readonly categories: readonly ClassificationLabel[];
	  };

/** A source column as supplied to {@link encodeTabularFeatures}; categorical dictionaries are optional. */
export type TabularColumnInput =
	| Extract<TabularColumn, { kind: 'numeric' }>
	| Extract<TabularColumn, { kind: 'datetime' }>
	| {
			readonly name: string;
			readonly kind: 'categorical';
			readonly categories?: readonly ClassificationLabel[];
	  };

/** Raw rows whose positions correspond to the columns; `null` marks a missing value. */
export type TabularRows = readonly (readonly (ClassificationLabel | null)[])[];

/** Numeric missing-value strategy. */
export type TabularNumericImputation =
	| { readonly strategy: 'mean' | 'median' | 'most-frequent' }
	| { readonly strategy: 'constant'; readonly fillValue: number };
/** Categorical missing-value strategy. */
export type TabularCategoricalImputation =
	| { readonly strategy: 'most-frequent' }
	| { readonly strategy: 'constant'; readonly fillValue: ClassificationLabel };
/** Scaling applied to numeric values or ordinal codes. */
export type TabularScaling = 'none' | 'standard' | 'min-max';
/** Calendar feature selections for datetime columns. */
export type TabularDatetimeFeature =
	| 'year'
	| 'month'
	| 'day-of-month'
	| 'day-of-week'
	| 'hour'
	| 'month-cyclical'
	| 'day-of-week-cyclical'
	| 'hour-cyclical'
	| 'elapsed-days'
	| 'is-weekend';
/** Individual datetime outputs after cyclical expansion. */
export type TabularDatetimeOutput =
	| 'year'
	| 'month'
	| 'day-of-month'
	| 'day-of-week'
	| 'hour'
	| 'month-sin'
	| 'month-cos'
	| 'day-of-week-sin'
	| 'day-of-week-cos'
	| 'hour-sin'
	| 'hour-cos'
	| 'elapsed-days'
	| 'is-weekend';
/**
 * Options for a datetime source column.
 * @example
 * ```ts
 * import type { TabularDatetimeOptions } from 'web-ml'
 * const options: TabularDatetimeOptions = { timeZone: 'America/New_York', features: ['hour', 'elapsed-days'] }
 * ```
 */
export interface TabularDatetimeOptions {
	readonly features?: readonly TabularDatetimeFeature[];
	readonly timeZone?: string;
	readonly weekendDays?: readonly number[];
	readonly imputation?: TabularNumericImputation;
	readonly missingIndicator?: boolean;
	readonly scaling?: TabularScaling;
}
/** One-hot encoding and optional rare-category grouping. */
export interface TabularOneHotEncoding {
	readonly kind: 'one-hot';
	readonly minFrequency?: number;
	readonly maxCategories?: number;
	readonly unknown?: 'ignore' | 'error';
}
/** Explicit categorical ordering and optional unknown code. */
export interface TabularOrdinalEncoding {
	readonly kind: 'ordinal';
	readonly order: readonly ClassificationLabel[];
	readonly unknownValue?: number;
}
/** Defaults or overrides for numeric columns. */
export interface TabularNumericOptions {
	readonly imputation?: TabularNumericImputation;
	readonly missingIndicator?: boolean;
	readonly scaling?: TabularScaling;
}
/** Defaults for categorical columns. */
export interface TabularCategoricalOptions {
	readonly imputation?: TabularCategoricalImputation;
	readonly missingIndicator?: boolean;
	readonly encoding?: TabularOneHotEncoding;
}
/** Per-column options, discriminated by source kind. */
export type TabularColumnOptions =
	| ({ readonly kind: 'numeric' } & TabularNumericOptions)
	| ({ readonly kind: 'datetime' } & TabularDatetimeOptions)
	| ({ readonly kind: 'categorical' } & Omit<TabularCategoricalOptions, 'encoding'> & {
				readonly encoding?: TabularOneHotEncoding | TabularOrdinalEncoding;
				readonly scaling?: TabularScaling;
			});

/**
 * Opt-in tabular preprocessing applied inside every fit.
 *
 * @example
 * ```ts
 * import type { TabularPreprocessingOptions } from 'web-ml'
 * const options: TabularPreprocessingOptions = {
 *   columns: [{ name: 'age', kind: 'numeric' }],
 *   numeric: { missingIndicator: true }
 * }
 * ```
 */
export interface TabularPreprocessingOptions {
	/** Source columns and their transport dictionaries, in raw row order. */
	readonly columns: readonly TabularColumn[];
	/** Centre numeric columns and divide by their population standard deviation. Default: `false`. */
	readonly standardize?: boolean;
	readonly numeric?: TabularNumericOptions;
	readonly categorical?: TabularCategoricalOptions;
	readonly datetime?: TabularDatetimeOptions;
	readonly columnOptions?: Readonly<Record<string, TabularColumnOptions>>;
}

/** Plain, structured-clone and JSON safe snapshot of a fitted transformer (version 1). */
export interface FittedTabularPreprocessorStateV1 {
	readonly version: 1;
	readonly standardize: boolean;
	readonly columns: readonly (
		| {
				readonly kind: 'numeric';
				readonly name: string;
				readonly mean: number;
				readonly scale: number;
		  }
		| {
				readonly kind: 'categorical';
				readonly name: string;
				readonly mode: ClassificationLabel;
				readonly categories: readonly ClassificationLabel[];
		  }
	)[];
}

/** An emitted feature's source and role. */
export type TabularOutputColumn =
	| {
			readonly source: string;
			readonly sourceIndex: number;
			readonly role: 'datetime';
			readonly output: TabularDatetimeOutput;
	  }
	| {
			readonly source: string;
			readonly sourceIndex: number;
			readonly role: 'value' | 'missing-indicator';
	  }
	| {
			readonly source: string;
			readonly sourceIndex: number;
			readonly role: 'category';
			readonly category: ClassificationLabel;
	  }
	| {
			readonly source: string;
			readonly sourceIndex: number;
			readonly role: 'infrequent';
			readonly categories: readonly ClassificationLabel[];
	  };

/** Fitted datetime expansion state. */
export interface FittedTabularDatetimeColumnState {
	readonly kind: 'datetime';
	readonly name: string;
	readonly imputation: {
		readonly strategy: 'mean' | 'median' | 'most-frequent' | 'constant';
		readonly value: number;
	};
	readonly missingIndicator: boolean;
	readonly timeZone: string;
	readonly weekendDays: readonly number[];
	readonly features: readonly TabularDatetimeFeature[];
	readonly reference: number | null;
	readonly scaling: TabularScaling;
	readonly scalers: readonly {
		readonly output:
			'year' | 'month' | 'day-of-month' | 'day-of-week' | 'hour' | 'elapsed-days';
		readonly offset: number;
		readonly scale: number;
	}[];
}

/** Plain version-2 snapshot of a fitted transformer. */
export interface FittedTabularPreprocessorStateV2 {
	readonly version: 2;
	readonly columns: readonly (
		| FittedTabularDatetimeColumnState
		| {
				readonly kind: 'numeric';
				readonly name: string;
				readonly imputation: {
					readonly strategy: 'mean' | 'median' | 'most-frequent' | 'constant';
					readonly value: number;
				};
				readonly missingIndicator: boolean;
				readonly scaling: TabularScaling;
				readonly offset: number;
				readonly scale: number;
		  }
		| {
				readonly kind: 'categorical';
				readonly name: string;
				readonly imputation: {
					readonly strategy: 'most-frequent' | 'constant';
					readonly value: ClassificationLabel;
				};
				readonly missingIndicator: boolean;
				readonly encoding:
					| {
							readonly kind: 'one-hot';
							readonly categories: readonly ClassificationLabel[];
							readonly infrequent: readonly ClassificationLabel[];
							readonly unknown: 'ignore' | 'error';
					  }
					| {
							readonly kind: 'ordinal';
							readonly order: readonly ClassificationLabel[];
							readonly unknownValue: number | null;
							readonly scaling: TabularScaling;
							readonly offset: number;
							readonly scale: number;
					  };
		  }
	)[];
}

/** Portable snapshots accepted by the transformer. */
export type FittedTabularPreprocessorState =
	FittedTabularPreprocessorStateV1 | FittedTabularPreprocessorStateV2;
type FittedColumn = FittedTabularPreprocessorStateV2['columns'][number];

/** Result of {@link encodeTabularFeatures}. */
export interface EncodedTabularFeatures {
	/** Row-major codes with one value per source column. Missing values are `NaN`. */
	readonly features: Float64Array;
	/** Transport columns carrying complete dictionaries, ready for `preprocessing.columns`. */
	readonly columns: readonly TabularColumn[];
}

function invalid(message: string): TrainingError {
	return new TrainingError('invalid-request', message);
}

function numerical(message: string): TrainingError {
	return new TrainingError('numerical-failure', message);
}

function isLabel(value: unknown): value is ClassificationLabel {
	return (
		typeof value === 'string' ||
		typeof value === 'boolean' ||
		(typeof value === 'number' && Number.isFinite(value))
	);
}

/**
 * Normalise negative zero. `-0` and `0` are the same category, as the label comparator ranks
 * them equal, so every stored or compared label passes through this function.
 */
function normalize(label: ClassificationLabel): ClassificationLabel {
	return label === 0 ? 0 : label;
}

/** Type-sensitive identity key: `true`, `'true'`, `2` and `'2'` never collide. @internal */
export function labelKey(label: ClassificationLabel): string {
	switch (typeof label) {
		case 'string':
			return `s:${label}`;
		case 'number':
			return `n:${label === 0 ? 0 : label}`;
		default:
			return `b:${label}`;
	}
}

function where(column: string, context: string | undefined): string {
	return `source column ${JSON.stringify(column)}${context ? ` (${context})` : ''}`;
}

function validateCategories(
	name: string,
	categories: unknown,
	required: boolean
): readonly ClassificationLabel[] | undefined {
	if (categories === undefined && !required) return undefined;
	if (!Array.isArray(categories))
		throw invalid(`Categorical column ${JSON.stringify(name)} requires a categories array.`);
	const seen = new Set<string>();
	const copy: ClassificationLabel[] = [];
	for (let index = 0; index < categories.length; index += 1) {
		if (!(index in categories))
			throw invalid(`Column ${JSON.stringify(name)} categories must not be sparse.`);
		const label: unknown = categories[index];
		if (!isLabel(label))
			throw invalid(
				`Column ${JSON.stringify(name)} categories must be strings, booleans or finite numbers.`
			);
		const key = labelKey(label);
		if (seen.has(key))
			throw invalid(`Column ${JSON.stringify(name)} lists category ${String(label)} twice.`);
		seen.add(key);
		copy.push(normalize(label));
	}
	return copy;
}

/**
 * Validate and copy source columns. Names must be nonempty and unique, and categorical
 * dictionaries must hold unique primitive labels.
 *
 * @param columns - Candidate column definitions.
 * @param requireDictionary - Whether every categorical column must carry its dictionary.
 * @returns Defensive copies of the validated columns.
 * @throws {TrainingError} With `invalid-request` for an empty, malformed or colliding schema.
 * @internal
 */
export function validateTabularColumns(
	columns: unknown,
	requireDictionary: boolean
): (TabularColumn | Extract<TabularColumnInput, { kind: 'categorical' }>)[] {
	if (!Array.isArray(columns) || columns.length === 0)
		throw invalid('Tabular preprocessing requires at least one source column.');
	const names = new Set<string>();
	const copy: (TabularColumn | Extract<TabularColumnInput, { kind: 'categorical' }>)[] = [];
	for (const entry of columns as readonly unknown[]) {
		if (typeof entry !== 'object' || entry === null)
			throw invalid('Each tabular column must be an object.');
		const column = entry as {
			readonly name?: unknown;
			readonly kind?: unknown;
			readonly categories?: unknown;
		};
		if (typeof column.name !== 'string' || column.name.length === 0)
			throw invalid('Each tabular column needs a nonempty name.');
		if (names.has(column.name))
			throw invalid(`Tabular column name ${JSON.stringify(column.name)} is not unique.`);
		names.add(column.name);
		if (column.kind === 'numeric') copy.push({ name: column.name, kind: 'numeric' });
		else if (column.kind === 'datetime') copy.push({ name: column.name, kind: 'datetime' });
		else if (column.kind === 'categorical') {
			const categories = validateCategories(
				column.name,
				column.categories,
				requireDictionary
			);
			copy.push(
				categories === undefined
					? { name: column.name, kind: 'categorical' }
					: { name: column.name, kind: 'categorical', categories }
			);
		} else throw invalid(`Column ${JSON.stringify(column.name)} has an unsupported kind.`);
	}
	return copy;
}

function requireRows(rows: unknown, width: number): readonly (readonly unknown[])[] {
	if (!Array.isArray(rows)) throw invalid('Tabular rows must be an array of rows.');
	for (let row = 0; row < rows.length; row += 1) {
		const cells: unknown = rows[row];
		if (!Array.isArray(cells)) throw invalid(`Row ${row} must be an array.`);
		if (cells.length !== width)
			throw invalid(
				`Row ${row} has ${cells.length} cells but the schema has ${width} columns.`
			);
		for (let column = 0; column < width; column += 1)
			if (!(column in cells)) throw invalid(`Row ${row} must not be sparse.`);
	}
	return rows as readonly (readonly unknown[])[];
}

/**
 * Pack raw tabular rows into row-major numeric codes without learning anything from them.
 *
 * Numeric cells are copied. Categorical cells become the position of the label in the column's
 * transport dictionary; a column without a dictionary receives first-seen codes. `null` is
 * missing in either kind, and `NaN` is also missing in numeric columns. A literal absent from a
 * supplied dictionary is encoded as `-1`, which is legal only when applying an already fitted
 * transform. No frequency, mode, scale, one-hot axis or target enters this operation. Pass the
 * returned `columns` as `preprocessing.columns` and to later calls for held-out rows so that
 * every source shares one dictionary.
 *
 * @param rows - Raw rows whose cell positions correspond to `columns`.
 * @param columns - Source columns, optionally with transport dictionaries.
 * @returns Caller-owned codes and the complete transport columns.
 * @throws {TrainingError} With `invalid-request` for an empty or colliding schema, invalid or
 * duplicate categories, ragged rows, a non-finite numeric cell or a cell of the wrong type.
 * No value is coerced or trimmed.
 * @example
 * ```ts
 * import { encodeTabularFeatures } from 'web-ml'
 *
 * const encoded = encodeTabularFeatures(
 *   [[21, 'blue'], [null, 'red'], [35, null]],
 *   [{ name: 'age', kind: 'numeric' }, { name: 'colour', kind: 'categorical' }]
 * )
 * // encoded.features -> [21, 0, NaN, 1, 35, NaN]; encoded.columns[1].categories -> ['blue', 'red']
 * ```
 */
export function encodeTabularFeatures(
	rows: TabularRows,
	columns: readonly TabularColumnInput[]
): EncodedTabularFeatures {
	const schema = validateTabularColumns(columns, false);
	const cells = requireRows(rows, schema.length);
	const lookups = schema.map((column) => {
		switch (column.kind) {
			case 'numeric':
			case 'datetime':
				return undefined;
			case 'categorical':
				break;
			default: {
				const exhaustive: never = column;
				return exhaustive;
			}
		}
		const labels: ClassificationLabel[] = [...(column.categories ?? [])];
		return {
			labels,
			index: new Map(labels.map((label, code) => [labelKey(label), code])),
			open: column.categories === undefined
		};
	});
	const features = new Float64Array(cells.length * schema.length);
	for (let row = 0; row < cells.length; row += 1)
		for (let index = 0; index < schema.length; index += 1) {
			const column = schema[index]!;
			const cell = cells[row]![index];
			const target = row * schema.length + index;
			switch (column.kind) {
				case 'datetime': {
					if (cell === null || (typeof cell === 'number' && Number.isNaN(cell)))
						features[target] = NaN;
					else if (
						typeof cell === 'number' &&
						Number.isFinite(cell) &&
						cell >= DATETIME_MIN &&
						cell <= DATETIME_MAX
					)
						features[target] = cell;
					else
						throw invalid(
							`Row ${row} column ${JSON.stringify(column.name)}: datetime cells must be finite epoch milliseconds in range, null or NaN.`
						);
					break;
				}
				case 'numeric': {
					if (cell === null || (typeof cell === 'number' && Number.isNaN(cell)))
						features[target] = Number.NaN;
					else if (typeof cell === 'number' && Number.isFinite(cell))
						features[target] = cell;
					else
						throw invalid(
							`Row ${row} column ${JSON.stringify(column.name)}: numeric cells must be finite numbers, null or NaN.`
						);
					break;
				}
				case 'categorical': {
					if (cell === null) {
						features[target] = Number.NaN;
						break;
					}
					if (!isLabel(cell))
						throw invalid(
							`Row ${row} column ${JSON.stringify(column.name)}: categorical cells must be finite strings, numbers, booleans or null.`
						);
					const lookup = lookups[index]!;
					const key = labelKey(cell);
					let code = lookup.index.get(key);
					if (code === undefined) {
						if (lookup.open) {
							code = lookup.labels.length;
							lookup.labels.push(normalize(cell));
							lookup.index.set(key, code);
						} else code = -1;
					}
					features[target] = code;
					break;
				}
				default: {
					const exhaustive: never = column;
					return exhaustive;
				}
			}
		}
	return {
		features,
		columns: schema.map((column, index) => {
			switch (column.kind) {
				case 'numeric':
					return { name: column.name, kind: 'numeric' as const };
				case 'datetime':
					return { name: column.name, kind: 'datetime' as const };
				case 'categorical':
					return {
						name: column.name,
						kind: 'categorical' as const,
						categories: lookups[index]!.labels
					};
				default: {
					const exhaustive: never = column;
					return exhaustive;
				}
			}
		})
	};
}

type NumericColumn = Extract<FittedColumn, { kind: 'numeric' }>;
type CategoricalColumn = Extract<FittedColumn, { kind: 'categorical' }>;
type DatetimeColumn = FittedTabularDatetimeColumnState;
type DatetimeScalar = DatetimeColumn['scalers'][number]['output'];
const datetimeScalar = (output: TabularDatetimeOutput): output is DatetimeScalar =>
	output === 'year' ||
	output === 'month' ||
	output === 'day-of-month' ||
	output === 'day-of-week' ||
	output === 'hour' ||
	output === 'elapsed-days';
const inDatetimeRange = (value: unknown): value is number =>
	typeof value === 'number' &&
	Number.isFinite(value) &&
	value >= DATETIME_MIN &&
	value <= DATETIME_MAX;

function checkScale(scale: unknown, offset: unknown, mode: unknown): asserts scale is number {
	if (mode !== 'none' && mode !== 'standard' && mode !== 'min-max')
		throw invalid('Invalid fitted scaling.');
	if (
		typeof offset !== 'number' ||
		!Number.isFinite(offset) ||
		typeof scale !== 'number' ||
		!Number.isFinite(scale) ||
		scale <= 0 ||
		(mode === 'none' && (offset !== 0 || scale !== 1))
	)
		throw invalid('Invalid fitted scale or offset.');
}

function sortedLabels(value: unknown, name: string): ClassificationLabel[] {
	const result = validateCategories(name, value, true)!;
	for (let i = 1; i < result.length; i++)
		if (compareClassificationLabels(result[i - 1]!, result[i]!) >= 0)
			throw invalid(`Column ${JSON.stringify(name)} vocabulary must be sorted and unique.`);
	return [...result];
}

function record(value: unknown): Record<string, unknown> {
	if (typeof value !== 'object' || value === null || Array.isArray(value))
		throw invalid('Invalid tabular preprocessor state.');
	return value as Record<string, unknown>;
}

type StateRecord = Record<string, unknown> & { name: string; missingIndicator: boolean };

function validateV2Column(value: unknown): FittedColumn {
	const c = record(value);
	if (typeof c.name !== 'string' || !c.name || typeof c.missingIndicator !== 'boolean')
		throw invalid('Invalid fitted column name or indicator.');
	if (c.kind !== 'numeric' && c.kind !== 'categorical' && c.kind !== 'datetime')
		throw invalid('Invalid fitted column kind.');
	return handlers[c.kind].validate(c as StateRecord);
}

function validateDatetime(c: StateRecord): DatetimeColumn {
	const imp = record(c.imputation);
	if (
		!['mean', 'median', 'most-frequent', 'constant'].includes(String(imp.strategy)) ||
		!inDatetimeRange(imp.value)
	)
		throw invalid(`Invalid datetime imputation for ${JSON.stringify(c.name)}.`);
	try {
		validateTimeZone(c.timeZone);
	} catch {
		throw invalid(
			`Invalid time zone ${JSON.stringify(c.timeZone)} for ${JSON.stringify(c.name)}.`
		);
	}
	const features = c.features;
	if (
		!Array.isArray(features) ||
		!features.length ||
		Array.from(features).some(
			(feature, i) =>
				!DATETIME_FEATURES.includes(feature) ||
				(i > 0 &&
					DATETIME_FEATURES.indexOf(features[i - 1]) >=
						DATETIME_FEATURES.indexOf(feature))
		)
	)
		throw invalid(`Invalid datetime features for ${JSON.stringify(c.name)}.`);
	const days = c.weekendDays;
	if (
		!Array.isArray(days) ||
		!days.length ||
		Array.from(days).some(
			(day, i) =>
				!Number.isInteger(day) || day < 1 || day > 7 || (i > 0 && days[i - 1] >= day)
		)
	)
		throw invalid(`Invalid datetime weekend days for ${JSON.stringify(c.name)}.`);
	if (features.includes('elapsed-days') ? !inDatetimeRange(c.reference) : c.reference !== null)
		throw invalid(`Invalid datetime reference for ${JSON.stringify(c.name)}.`);
	const outputs = datetimeOutputs(features).filter(datetimeScalar);
	if (!Array.isArray(c.scalers) || c.scalers.length !== outputs.length)
		throw invalid(`Invalid datetime scalers for ${JSON.stringify(c.name)}.`);
	const scalerValues = c.scalers;
	const scalers = outputs.map((output, index) => {
		if (!Object.prototype.hasOwnProperty.call(scalerValues, index))
			throw invalid(`Invalid datetime scaler for ${JSON.stringify(c.name)}.`);
		const scaler = record(scalerValues[index]);
		if (scaler.output !== output)
			throw invalid(`Invalid datetime scaler for ${JSON.stringify(c.name)}.`);
		checkScale(scaler.scale, scaler.offset, c.scaling);
		return { output, offset: scaler.offset as number, scale: scaler.scale };
	});
	if (c.scaling !== 'none' && c.scaling !== 'standard' && c.scaling !== 'min-max')
		throw invalid('Invalid fitted scaling.');
	return {
		kind: 'datetime',
		name: c.name,
		imputation: {
			strategy: imp.strategy as DatetimeColumn['imputation']['strategy'],
			value: imp.value
		},
		missingIndicator: c.missingIndicator,
		timeZone: c.timeZone,
		weekendDays: [...days],
		features: [...features],
		reference: c.reference as number | null,
		scaling: c.scaling,
		scalers
	};
}

function validateNumeric(c: StateRecord): FittedColumn {
	const imp = record(c.imputation);
	if (
		!['mean', 'median', 'most-frequent', 'constant'].includes(String(imp.strategy)) ||
		typeof imp.value !== 'number' ||
		!Number.isFinite(imp.value)
	)
		throw invalid('Invalid fitted numeric imputation.');
	checkScale(c.scale, c.offset, c.scaling);
	return {
		kind: 'numeric',
		name: c.name,
		imputation: {
			strategy: imp.strategy as NumericColumn['imputation']['strategy'],
			value: imp.value
		},
		missingIndicator: c.missingIndicator,
		scaling: c.scaling as TabularScaling,
		offset: c.offset as number,
		scale: c.scale
	};
}

function validateCategorical(c: StateRecord): FittedColumn {
	const imp = record(c.imputation);
	if ((imp.strategy !== 'constant' && imp.strategy !== 'most-frequent') || !isLabel(imp.value))
		throw invalid('Invalid fitted categorical imputation.');
	const e = record(c.encoding);
	let encoding: CategoricalColumn['encoding'];
	if (e.kind === 'one-hot') {
		const categories = sortedLabels(e.categories, c.name),
			infrequent = sortedLabels(e.infrequent, c.name);
		if (!categories.length && !infrequent.length) throw invalid('Empty fitted vocabulary.');
		const keys = new Set(categories.map(labelKey));
		if (infrequent.some((x) => keys.has(labelKey(x))))
			throw invalid('Overlapping fitted vocabularies.');
		if (e.unknown !== 'ignore' && e.unknown !== 'error') throw invalid('Invalid unknown mode.');
		if (
			imp.strategy === 'most-frequent' &&
			![...categories, ...infrequent].some(
				(x) => labelKey(x) === labelKey(imp.value as ClassificationLabel)
			)
		)
			throw invalid('Fitted mode is outside vocabulary.');
		encoding = { kind: 'one-hot', categories, infrequent, unknown: e.unknown };
	} else if (e.kind === 'ordinal') {
		const order = validateCategories(c.name, e.order, true)!;
		if (
			!order.length ||
			(e.unknownValue !== null &&
				(typeof e.unknownValue !== 'number' || !Number.isFinite(e.unknownValue)))
		)
			throw invalid('Invalid fitted ordinal encoding.');
		if (!order.some((x) => labelKey(x) === labelKey(imp.value as ClassificationLabel)))
			throw invalid('Fitted imputation is outside order.');
		checkScale(e.scale, e.offset, e.scaling);
		encoding = {
			kind: 'ordinal',
			order: [...order],
			unknownValue: e.unknownValue as number | null,
			scaling: e.scaling as TabularScaling,
			offset: e.offset as number,
			scale: e.scale
		};
	} else throw invalid('Invalid fitted encoding.');
	return {
		kind: 'categorical',
		name: c.name,
		imputation: { strategy: imp.strategy, value: normalize(imp.value) },
		missingIndicator: c.missingIndicator,
		encoding
	};
}

function v1Column(value: unknown, standardize: boolean): FittedColumn {
	const c = record(value);
	if (typeof c.name !== 'string' || !c.name) throw invalid('Invalid fitted column name.');
	if (c.kind === 'numeric') {
		if (
			typeof c.mean !== 'number' ||
			!Number.isFinite(c.mean) ||
			typeof c.scale !== 'number' ||
			!Number.isFinite(c.scale) ||
			c.scale <= 0
		)
			throw invalid('Invalid version-1 numeric state.');
		return {
			kind: 'numeric',
			name: c.name,
			imputation: { strategy: 'mean', value: c.mean },
			missingIndicator: false,
			scaling: standardize ? 'standard' : 'none',
			offset: standardize ? c.mean : 0,
			scale: standardize ? c.scale : 1
		};
	}
	if (c.kind !== 'categorical') throw invalid('Invalid fitted column kind.');
	const categories = sortedLabels(c.categories, c.name);
	if (
		!categories.length ||
		!isLabel(c.mode) ||
		!categories.some((x) => labelKey(x) === labelKey(c.mode as ClassificationLabel))
	)
		throw invalid('Invalid version-1 categorical state.');
	return {
		kind: 'categorical',
		name: c.name,
		imputation: { strategy: 'most-frequent', value: normalize(c.mode) },
		missingIndicator: false,
		encoding: { kind: 'one-hot', categories, infrequent: [], unknown: 'ignore' }
	};
}

function copyColumn(column: FittedColumn): FittedColumn {
	return handlers[column.kind].copy(column);
}

function layout(
	column: FittedColumn,
	sourceIndex: number
): { names: string[]; columns: TabularOutputColumn[] } {
	const names: string[] = [],
		columns: TabularOutputColumn[] = [];
	const source = column.name;
	handlers[column.kind].layout(column, sourceIndex, names, columns);
	if (column.missingIndicator) {
		names.push(JSON.stringify([source, { missing: true }]));
		columns.push({ source, sourceIndex, role: 'missing-indicator' });
	}
	return { names, columns };
}

function unknownCategory(name: string, value: ClassificationLabel | -1, context?: string): never {
	throw invalid(`${where(name, context)} contains unknown category ${JSON.stringify(value)}.`);
}

/**
 * A frozen tabular transformer that maps raw rows to the finite features an estimator was fitted on.
 *
 * Instances are immutable. Obtain one from a fitted result with {@link FittedTabularPreprocessor.fromJSON}
 * or from a hydrated run, tuning result or cross-validation refit.
 */
export class FittedTabularPreprocessor {
	/** Names of emitted features in output order. */
	readonly featureNamesOut: readonly string[];
	/** Source and role for each emitted feature. */
	readonly outputColumns: readonly TabularOutputColumn[];
	private readonly columns: readonly FittedColumn[];

	private constructor(columns: readonly FittedColumn[]) {
		this.columns = columns.map(copyColumn);
		const pieces = this.columns.map(layout);
		this.featureNamesOut = Object.freeze(pieces.flatMap((piece) => piece.names));
		this.outputColumns = Object.freeze(
			pieces.flatMap((piece) => piece.columns).map((column) => Object.freeze(column))
		);
	}
	/** @internal Build from validated fitting statistics. */
	static fromValidated(state: FittedTabularPreprocessorStateV2): FittedTabularPreprocessor {
		return new FittedTabularPreprocessor(state.columns);
	}
	/**
	 * Validate and copy a portable version-1 or version-2 snapshot.
	 * @param state - Value produced by {@link FittedTabularPreprocessor.toJSON} or read from a portable result.
	 * @returns A transformer that shares no storage with `state`.
	 * @throws {TrainingError} With `invalid-request` for an unsupported version, malformed shape,
	 * non-finite statistic, invalid scale, duplicate or empty name, or invalid vocabulary.
	 * @example
	 * ```ts
	 * import { FittedTabularPreprocessor } from 'web-ml'
	 * const restored = FittedTabularPreprocessor.fromJSON(result.preprocessorState)
	 * const features = restored.transform([[40, 'green']])
	 * ```
	 */
	static fromJSON(state: unknown): FittedTabularPreprocessor {
		const value = record(state);
		if (value.version !== 1 && value.version !== 2)
			throw invalid('Unsupported tabular preprocessor state version.');
		if (value.version === 1 && typeof value.standardize !== 'boolean')
			throw invalid('Invalid version-1 standardize flag.');
		if (!Array.isArray(value.columns) || !value.columns.length)
			throw invalid('Tabular preprocessor state needs at least one column.');
		const columns = value.columns.map((c) =>
			value.version === 1 ? v1Column(c, value.standardize as boolean) : validateV2Column(c)
		);
		if (new Set(columns.map((c) => c.name)).size !== columns.length)
			throw invalid('Tabular preprocessor column names must be unique.');
		return new FittedTabularPreprocessor(columns);
	}
	/**
	 * Export a fresh version-2 snapshot of the learnt statistics and vocabularies.
	 * @returns A plain version-2 state; mutating it never changes this instance.
	 * @throws This method does not throw.
	 * @example
	 * ```ts
	 * const state = preprocessor.toJSON()
	 * ```
	 */
	toJSON(): FittedTabularPreprocessorStateV2 {
		return { version: 2, columns: this.columns.map(copyColumn) };
	}
	/**
	 * Transform raw rows with the frozen state. Missing cells take the fitted imputation value;
	 * categories outside the fitted vocabulary follow the configured unknown-category mode.
	 * Nothing is learnt from `rows`.
	 * @param rows - Raw rows in source-column order.
	 * @returns An owned tensor of shape `[rows.length, featureNamesOut.length]`.
	 * @throws {TrainingError} With `invalid-request` for ragged rows, a non-finite input or a cell
	 * of the wrong type, and `numerical-failure` when a finite input produces a non-finite feature.
	 * @example
	 * ```ts
	 * const features = preprocessor.transform([[40, 'green'], [null, 'blue']])
	 * const labels = model.predict(features)
	 * ```
	 */
	transform(rows: TabularRows): NumericTensor {
		const cells = requireRows(rows, this.columns.length);
		const transport: TabularColumn[] = this.columns.map((c) => {
			switch (c.kind) {
				case 'numeric':
					return { kind: 'numeric', name: c.name };
				case 'datetime':
					return { kind: 'datetime', name: c.name };
				case 'categorical':
					return { kind: 'categorical', name: c.name, categories: [] };
				default: {
					const exhaustive: never = c;
					return exhaustive;
				}
			}
		});
		const dictionaries = this.columns.map((c) =>
			c.kind === 'categorical' ? new Map<string, number>() : undefined
		);
		const codes = new Float64Array(cells.length * this.columns.length);
		for (let row = 0; row < cells.length; row++)
			for (let i = 0; i < this.columns.length; i++) {
				const c = this.columns[i]!,
					cell = cells[row]![i],
					t = transport[i]!;
				switch (c.kind) {
					case 'datetime': {
						if (cell === null || (typeof cell === 'number' && Number.isNaN(cell)))
							codes[row * this.columns.length + i] = NaN;
						else if (inDatetimeRange(cell)) codes[row * this.columns.length + i] = cell;
						else
							throw invalid(
								`Row ${row} column ${JSON.stringify(c.name)}: datetime cells must be finite epoch milliseconds in range, null or NaN.`
							);
						break;
					}
					case 'numeric': {
						if (cell === null || (typeof cell === 'number' && Number.isNaN(cell)))
							codes[row * this.columns.length + i] = NaN;
						else if (typeof cell === 'number' && Number.isFinite(cell))
							codes[row * this.columns.length + i] = cell;
						else
							throw invalid(
								`Row ${row} column ${JSON.stringify(c.name)}: invalid numeric cell.`
							);
						break;
					}
					case 'categorical': {
						if (cell === null) codes[row * this.columns.length + i] = NaN;
						else if (isLabel(cell) && t.kind === 'categorical') {
							const list = t.categories as ClassificationLabel[];
							const key = labelKey(cell),
								dictionary = dictionaries[i]!;
							let index = dictionary.get(key);
							if (index === undefined) {
								index = list.length;
								list.push(normalize(cell));
								dictionary.set(key, index);
							}
							codes[row * this.columns.length + i] = index;
						} else
							throw invalid(
								`Row ${row} column ${JSON.stringify(c.name)}: invalid categorical cell.`
							);
						break;
					}
					default: {
						const exhaustive: never = c;
						return exhaustive;
					}
				}
			}
		const width = this.featureNamesOut.length,
			output = new Float64Array(cells.length * width);
		this.transformCoded(codes, cells.length, transport, output);
		return reshape(array(output as unknown as number[]), [
			cells.length,
			width
		]) as unknown as NumericTensor;
	}
	/**
	 * Apply the frozen state to coded rows into caller-supplied storage. Shared by literal
	 * inference and worker-side scoring so that both paths run the same checked arithmetic.
	 * @param codes - Row-major source codes.
	 * @param rowCount - Number of rows.
	 * @param transport - Source dictionaries.
	 * @param output - Caller-owned output buffer.
	 * @param context - Optional error location.
	 * @param allocation - Allocation boundary for worker memory handling.
	 * @returns Nothing; `output` holds the finite features.
	 * @throws {TrainingError} With `invalid-request` for a mismatched schema, non-integer or
	 * out-of-range code, raw infinity or wrong buffer length, and `numerical-failure` when the
	 * arithmetic yields a non-finite feature. `output` is unspecified after a failure.
	 * @internal
	 */
	transformCoded(
		codes: Float64Array,
		rowCount: number,
		transport: readonly TabularColumn[],
		output: Float64Array,
		context?: string,
		allocation: <T>(allocate: () => T) => T = (allocate) => allocate()
	): void {
		const sourceWidth = this.columns.length,
			width = this.featureNamesOut.length;
		if (
			transport.length !== sourceWidth ||
			!Number.isSafeInteger(rowCount) ||
			rowCount < 0 ||
			codes.length !== rowCount * sourceWidth ||
			output.length !== rowCount * width
		)
			throw invalid('Feature codes or output do not match declared dimensions.');
		const offsets = allocation(() => new Int32Array(sourceWidth));
		const widths = allocation(() => new Int32Array(sourceWidth));
		const lookups = allocation(() =>
			this.columns.map((c) =>
				c.kind === 'categorical'
					? allocation(() => {
							const entries =
								c.encoding.kind === 'ordinal'
									? c.encoding.order
									: [...c.encoding.categories, ...c.encoding.infrequent];
							const result = new Map<string, number>();
							for (let position = 0; position < entries.length; position++)
								result.set(
									labelKey(entries[position]!),
									c.encoding.kind === 'one-hot' &&
										position >= c.encoding.categories.length
										? c.encoding.categories.length
										: position
								);
							return result;
						})
					: undefined
			)
		);
		const datetimeContexts = this.columns.some((c) => c.kind === 'datetime')
			? allocation(() =>
					this.columns.map((c) =>
						c.kind === 'datetime'
							? allocation(() => createDatetimeContext(c.timeZone))
							: undefined
					)
				)
			: undefined;
		let offset = 0;
		for (let i = 0; i < sourceWidth; i++) {
			const c = this.columns[i]!,
				t = transport[i]!;
			if (!t || t.name !== c.name || t.kind !== c.kind)
				throw invalid('Transport schema does not match fitted source columns.');
			offsets[i] = offset;
			widths[i] = handlers[c.kind].width(c) + (c.missingIndicator ? 1 : 0);
			offset += widths[i]!;
		}
		for (let row = 0; row < rowCount; row++)
			for (let i = 0; i < sourceWidth; i++) {
				const c = this.columns[i]!,
					raw = codes[row * sourceWidth + i]!,
					at = row * width + offsets[i]!,
					missing = Number.isNaN(raw);
				const blockWidth = widths[i]!;
				for (let j = 0; j < blockWidth; j++) output[at + j] = 0;
				if (c.kind === 'datetime')
					allocation(() =>
						handlers.datetime.apply(
							c,
							raw,
							transport[i]!,
							output,
							at,
							lookups[i],
							context,
							datetimeContexts![i]
						)
					);
				else handlers[c.kind].apply(c, raw, transport[i]!, output, at, lookups[i], context);
				if (c.missingIndicator) output[at + blockWidth - 1] = missing ? 1 : 0;
			}
		if (datetimeContexts) reportDatetimeMemos(datetimeContexts);
	}
}

function statistics(
	count: number,
	at: (index: number) => number,
	mode: TabularScaling,
	name: string,
	context?: string
): { offset: number; scale: number } {
	if (mode === 'none') return { offset: 0, scale: 1 };
	if (mode === 'min-max') {
		let min = Infinity,
			max = -Infinity;
		for (let i = 0; i < count; i++) {
			const v = at(i);
			min = Math.min(min, v);
			max = Math.max(max, v);
		}
		const range = max - min;
		if (!Number.isFinite(range))
			throw numerical(`${where(name, context)} produced a non-finite statistic.`);
		return { offset: min, scale: range || 1 };
	}
	const accumulate = (divisor: number) => {
		let centre = 0,
			squares = 0;
		for (let i = 0; i < count; i++) {
			const v = at(i) / divisor;
			const delta = v - centre;
			centre += delta / (i + 1);
			squares += delta * (v - centre);
		}
		return { centre, squares };
	};
	let magnitude = 1,
		pass = accumulate(1);
	if (!Number.isFinite(pass.centre) || !Number.isFinite(pass.squares)) {
		magnitude = 0;
		for (let i = 0; i < count; i++) magnitude = Math.max(magnitude, Math.abs(at(i)));
		pass = accumulate(magnitude || 1);
	}
	const offset = pass.centre * magnitude,
		spread = Math.sqrt(pass.squares / count) * magnitude;
	if (!Number.isFinite(offset) || !Number.isFinite(spread))
		throw numerical(`${where(name, context)} produced a non-finite statistic.`);
	return { offset, scale: spread || 1 };
}

function numericFit(
	c: Extract<TabularColumn, { kind: 'numeric' }>,
	codes: Float64Array,
	rowCount: number,
	width: number,
	index: number,
	option: Extract<EffectiveTabularOptions, { kind: 'numeric' }>,
	context?: string
): NumericColumn {
	const at = (row: number) => codes[row * width + index]!;
	let observed = 0;
	for (let row = 0; row < rowCount; row++) {
		const v = at(row);
		if (Number.isNaN(v)) continue;
		if (!Number.isFinite(v))
			throw invalid(`${where(c.name, context)} contains an infinite value.`);
		observed++;
	}
	const strategy = option.imputation.strategy;
	if (!observed && strategy !== 'constant')
		throw invalid(`${where(c.name, context)} has no observed values to fit.`);
	let fill: number;
	if (option.imputation.strategy === 'constant') fill = option.imputation.fillValue;
	else if (strategy === 'median') {
		const sorted = new Float64Array(observed);
		let j = 0;
		for (let row = 0; row < rowCount; row++) {
			const v = at(row);
			if (!Number.isNaN(v)) sorted[j++] = v;
		}
		sorted.sort();
		const m = Math.floor(sorted.length / 2);
		if (sorted.length % 2) fill = sorted[m]!;
		else {
			const a = sorted[m - 1]!,
				b = sorted[m]!;
			fill = a === b ? a : a < 0 !== b < 0 ? (a + b) / 2 : a + (b - a) / 2;
		}
	} else if (strategy === 'most-frequent') {
		const counts = new Map<number, number>();
		let bestCount = 0;
		fill = Infinity;
		for (let row = 0; row < rowCount; row++) {
			const v = at(row);
			if (Number.isNaN(v)) continue;
			const count = (counts.get(v) ?? 0) + 1;
			counts.set(v, count);
			if (count > bestCount || (count === bestCount && v < fill)) {
				fill = v;
				bestCount = count;
			}
		}
	} else {
		const accumulate = (divisor: number) => {
			let centre = 0,
				count = 0,
				squares = 0;
			for (let row = 0; row < rowCount; row++) {
				const raw = at(row);
				if (Number.isNaN(raw)) continue;
				const v = raw / divisor;
				count++;
				const delta = v - centre;
				centre += delta / count;
				squares += delta * (v - centre);
			}
			return { centre, squares };
		};
		let magnitude = 1,
			pass = accumulate(1);
		if (!Number.isFinite(pass.centre) || !Number.isFinite(pass.squares)) {
			magnitude = 0;
			for (let row = 0; row < rowCount; row++) {
				const v = at(row);
				if (!Number.isNaN(v)) magnitude = Math.max(magnitude, Math.abs(v));
			}
			pass = accumulate(magnitude || 1);
		}
		fill = pass.centre * magnitude;
	}
	if (!Number.isFinite(fill))
		throw numerical(`${where(c.name, context)} produced a non-finite statistic.`);
	const imputed = (row: number) => (Number.isNaN(at(row)) ? fill : at(row));
	let stats = statistics(rowCount, imputed, option.scaling, c.name, context);
	// Preserve the version-1 Welford reduction for the default mean-imputation path.
	if (strategy === 'mean' && option.scaling === 'standard') {
		const pass = (divisor: number) => {
			let n = 0,
				centre = 0,
				squares = 0;
			for (let row = 0; row < rowCount; row++) {
				const raw = at(row);
				if (Number.isNaN(raw)) continue;
				const v = raw / divisor;
				n++;
				const d = v - centre;
				centre += d / n;
				squares += d * (v - centre);
			}
			return { centre, squares };
		};
		let magnitude = 1,
			result = pass(1);
		if (!Number.isFinite(result.centre) || !Number.isFinite(result.squares)) {
			magnitude = 0;
			for (let row = 0; row < rowCount; row++) {
				const v = at(row);
				if (!Number.isNaN(v)) magnitude = Math.max(magnitude, Math.abs(v));
			}
			result = pass(magnitude || 1);
		}
		const spread = Math.sqrt(result.squares / rowCount) * magnitude;
		if (!Number.isFinite(spread))
			throw numerical(`${where(c.name, context)} produced a non-finite statistic.`);
		stats = { offset: fill, scale: spread || 1 };
	}
	return {
		kind: 'numeric',
		name: c.name,
		imputation: { strategy, value: fill },
		missingIndicator: option.missingIndicator,
		scaling: option.scaling,
		...stats
	};
}

function datetimeFit(
	c: Extract<TabularColumn, { kind: 'datetime' }>,
	codes: Float64Array,
	rowCount: number,
	width: number,
	index: number,
	option: Extract<EffectiveTabularOptions, { kind: 'datetime' }>,
	context?: string
): DatetimeColumn {
	for (let row = 0; row < rowCount; row++) {
		const value = codes[row * width + index]!;
		if (!Number.isNaN(value) && !inDatetimeRange(value))
			throw invalid(`${where(c.name, context)} contains an invalid datetime instant.`);
	}
	const numeric = numericFit(
		{ kind: 'numeric', name: c.name },
		codes,
		rowCount,
		width,
		index,
		{
			kind: 'numeric',
			imputation: option.imputation,
			missingIndicator: option.missingIndicator,
			scaling: 'none'
		},
		context
	);
	const fill =
		numeric.imputation.strategy === 'mean'
			? clampDatetimeMean(numeric.imputation.value)
			: numeric.imputation.value;
	const instantAt = (row: number) => {
		const value = codes[row * width + index]!;
		return Number.isNaN(value) ? fill : value;
	};
	const features = DATETIME_FEATURES.filter((feature) => option.features.includes(feature));
	let reference: number | null = null;
	if (features.includes('elapsed-days')) {
		reference = Infinity;
		for (let row = 0; row < rowCount; row++) reference = Math.min(reference, instantAt(row));
		if (!Number.isFinite(reference)) reference = fill;
	}
	const datetimeContext = createDatetimeContext(option.timeZone);
	const weekendDays = [...option.weekendDays].sort((a, b) => a - b);
	const scalers = datetimeOutputs(features)
		.filter(datetimeScalar)
		.map((output) => ({
			output,
			...statistics(
				rowCount,
				(row) =>
					datetimeValue(output, instantAt(row), reference, weekendDays, datetimeContext),
				option.scaling,
				c.name,
				context
			)
		}));
	reportDatetimeMemos([datetimeContext]);
	return {
		kind: 'datetime',
		name: c.name,
		imputation: { strategy: numeric.imputation.strategy, value: fill },
		missingIndicator: option.missingIndicator,
		timeZone: option.timeZone,
		weekendDays,
		features,
		reference,
		scaling: option.scaling,
		scalers
	};
}

function categoricalFit(
	c: Extract<TabularColumn, { kind: 'categorical' }>,
	codes: Float64Array,
	rowCount: number,
	width: number,
	index: number,
	option: Extract<EffectiveTabularOptions, { kind: 'categorical' }>,
	context?: string
): CategoricalColumn {
	const at = (row: number) => codes[row * width + index]!;
	const counts = new Map<string, { label: ClassificationLabel; count: number }>();
	let missing = 0;
	for (let row = 0; row < rowCount; row++) {
		const v = at(row);
		if (Number.isNaN(v)) {
			missing++;
			continue;
		}
		if (v === -1)
			throw invalid(
				`${where(c.name, context)} contains an unknown category, which is valid only when applying a fitted transform.`
			);
		if (!Number.isInteger(v) || v < 0 || v >= c.categories.length)
			throw invalid(`${where(c.name, context)} contains an invalid category code.`);
		const label = c.categories[v]!,
			key = labelKey(label),
			old = counts.get(key);
		counts.set(key, { label, count: (old?.count ?? 0) + 1 });
	}
	if (!counts.size && option.imputation.strategy !== 'constant')
		throw invalid(`${where(c.name, context)} has no observed values to fit.`);
	const order =
		option.encoding.kind === 'ordinal'
			? option.encoding.order
			: [...counts.values()].map((x) => x.label).sort(compareClassificationLabels);
	const ranked = [...counts.values()].sort(
		(a, b) =>
			b.count - a.count ||
			order.findIndex((x) => labelKey(x) === labelKey(a.label)) -
				order.findIndex((x) => labelKey(x) === labelKey(b.label))
	);
	const fill =
		option.imputation.strategy === 'constant' ? option.imputation.fillValue : ranked[0]!.label;
	let encoding: CategoricalColumn['encoding'];
	if (option.encoding.kind === 'ordinal') {
		const ordinal = option.encoding,
			fillCode = ordinal.order.findIndex((x) => labelKey(x) === labelKey(fill));
		const atCode = (row: number) => {
			const v = at(row);
			return Number.isNaN(v)
				? fillCode
				: ordinal.order.findIndex((x) => labelKey(x) === labelKey(c.categories[v]!));
		};
		encoding = {
			kind: 'ordinal',
			order: [...ordinal.order],
			unknownValue: ordinal.unknownValue ?? null,
			scaling: option.scaling ?? 'none',
			...statistics(rowCount, atCode, option.scaling ?? 'none', c.name, context)
		};
	} else {
		if (missing) {
			const key = labelKey(fill),
				old = counts.get(key);
			counts.set(key, { label: fill, count: (old?.count ?? 0) + missing });
		}
		const vocabulary = [...counts.values()].sort((a, b) =>
			compareClassificationLabels(a.label, b.label)
		);
		const minimum = option.encoding.minFrequency ?? 0,
			threshold = minimum < 1 ? minimum * rowCount : minimum;
		const infrequent = new Set(
			vocabulary.filter((v) => v.count < threshold).map((v) => labelKey(v.label))
		);
		const cap = option.encoding.maxCategories;
		if (
			cap !== undefined &&
			vocabulary.length - infrequent.size + (infrequent.size ? 1 : 0) > cap
		) {
			const frequent = vocabulary
				.filter((v) => !infrequent.has(labelKey(v.label)))
				.sort((a, b) => b.count - a.count || compareClassificationLabels(a.label, b.label));
			for (const item of frequent.slice(cap - 1)) infrequent.add(labelKey(item.label));
		}
		encoding = {
			kind: 'one-hot',
			categories: vocabulary
				.filter((v) => !infrequent.has(labelKey(v.label)))
				.map((v) => v.label),
			infrequent: vocabulary
				.filter((v) => infrequent.has(labelKey(v.label)))
				.map((v) => v.label),
			unknown: option.encoding.unknown ?? 'ignore'
		};
	}
	return {
		kind: 'categorical',
		name: c.name,
		imputation: { strategy: option.imputation.strategy, value: fill },
		missingIndicator: option.missingIndicator,
		encoding
	};
}

type KindHandler = {
	validate: (state: StateRecord) => FittedColumn;
	copy: (column: FittedColumn) => FittedColumn;
	width: (column: FittedColumn) => number;
	layout: (
		column: FittedColumn,
		index: number,
		names: string[],
		columns: TabularOutputColumn[]
	) => void;
	apply: (
		column: FittedColumn,
		raw: number,
		transport: TabularColumn,
		output: Float64Array,
		at: number,
		lookup: Map<string, number> | undefined,
		context?: string,
		datetimeContext?: DatetimeContext
	) => void;
	fit: (
		column: TabularColumn,
		codes: Float64Array,
		rows: number,
		width: number,
		index: number,
		options: EffectiveTabularOptions,
		context?: string
	) => FittedColumn;
};

const handlers: Record<FittedColumn['kind'], KindHandler> = {
	datetime: {
		validate: validateDatetime,
		copy: (column) => validateDatetime(column as unknown as StateRecord),
		width: (column) => datetimeOutputs((column as DatetimeColumn).features).length,
		layout: (column, sourceIndex, names, columns) => {
			for (const output of datetimeOutputs((column as DatetimeColumn).features)) {
				names.push(JSON.stringify([column.name, { datetime: output }]));
				columns.push({ source: column.name, sourceIndex, role: 'datetime', output });
			}
		},
		apply: (column, raw, _transport, output, at, _lookup, context, datetimeContext) => {
			const c = column as DatetimeColumn;
			if (!Number.isNaN(raw) && !inDatetimeRange(raw))
				throw invalid(`${where(c.name, context)} contains an invalid datetime instant.`);
			const instant = Number.isNaN(raw) ? c.imputation.value : raw;
			for (const [i, part] of datetimeOutputs(c.features).entries()) {
				const value = datetimeValue(
					part,
					instant,
					c.reference,
					c.weekendDays,
					datetimeContext!
				);
				const scaler = c.scalers.find((item) => item.output === part);
				const feature =
					scaler && c.scaling !== 'none' ? (value - scaler.offset) / scaler.scale : value;
				if (!Number.isFinite(feature))
					throw numerical(
						`${where(c.name, context)} produced a non-finite feature after transformation.`
					);
				output[at + i] = feature;
			}
		},
		fit: (column, codes, rows, width, index, options, context) =>
			datetimeFit(
				column as Extract<TabularColumn, { kind: 'datetime' }>,
				codes,
				rows,
				width,
				index,
				options as Extract<EffectiveTabularOptions, { kind: 'datetime' }>,
				context
			)
	},
	numeric: {
		validate: validateNumeric,
		copy: (column) => validateNumeric(column as unknown as StateRecord),
		width: () => 1,
		layout: (column, sourceIndex, names, columns) => {
			names.push(JSON.stringify([column.name]));
			columns.push({ source: column.name, sourceIndex, role: 'value' });
		},
		apply: (column, raw, _transport, output, at, _lookup, context) => {
			const c = column as NumericColumn,
				missing = Number.isNaN(raw);
			if (!missing && !Number.isFinite(raw))
				throw invalid(`${where(c.name, context)} contains an infinite value.`);
			const value = missing ? c.imputation.value : raw;
			const feature = c.scaling === 'none' ? value : (value - c.offset) / c.scale;
			if (!Number.isFinite(feature))
				throw numerical(
					`${where(c.name, context)} produced a non-finite feature after transformation.`
				);
			output[at] = feature;
		},
		fit: (column, codes, rows, width, index, options, context) =>
			numericFit(
				column as Extract<TabularColumn, { kind: 'numeric' }>,
				codes,
				rows,
				width,
				index,
				options as Extract<EffectiveTabularOptions, { kind: 'numeric' }>,
				context
			)
	},
	categorical: {
		validate: validateCategorical,
		copy: (column) => validateCategorical(column as unknown as StateRecord),
		width: (column) => {
			const encoding = (column as CategoricalColumn).encoding;
			return encoding.kind === 'ordinal'
				? 1
				: encoding.categories.length + (encoding.infrequent.length ? 1 : 0);
		},
		layout: (column, sourceIndex, names, columns) => {
			const c = column as CategoricalColumn,
				source = c.name;
			if (c.encoding.kind === 'ordinal') {
				names.push(JSON.stringify([source]));
				columns.push({ source, sourceIndex, role: 'value' });
				return;
			}
			for (const category of c.encoding.categories) {
				names.push(JSON.stringify([source, category]));
				columns.push({ source, sourceIndex, role: 'category', category });
			}
			if (c.encoding.infrequent.length) {
				names.push(JSON.stringify([source, { infrequent: true }]));
				columns.push({
					source,
					sourceIndex,
					role: 'infrequent',
					categories: Object.freeze([...c.encoding.infrequent])
				});
			}
		},
		apply: (column, raw, transport, output, at, lookup, context) => {
			const c = column as CategoricalColumn,
				t = transport as Extract<TabularColumn, { kind: 'categorical' }>;
			let label: ClassificationLabel | undefined;
			if (Number.isNaN(raw)) label = c.imputation.value;
			else if (raw !== -1) {
				if (!Number.isInteger(raw) || raw < 0 || raw >= t.categories.length)
					throw invalid(`${where(c.name, context)} contains an invalid category code.`);
				label = t.categories[raw]!;
			}
			const e = c.encoding;
			if (e.kind === 'one-hot') {
				const position = label === undefined ? undefined : lookup!.get(labelKey(label));
				if (position !== undefined) output[at + position] = 1;
				else if (e.unknown === 'error') unknownCategory(c.name, label ?? -1, context);
			} else {
				const position = label === undefined ? undefined : lookup!.get(labelKey(label));
				if (position === undefined && e.unknownValue === null)
					unknownCategory(c.name, label ?? -1, context);
				const value = position === undefined ? e.unknownValue! : position;
				const feature = e.scaling === 'none' ? value : (value - e.offset) / e.scale;
				if (!Number.isFinite(feature))
					throw numerical(
						`${where(c.name, context)} produced a non-finite feature after transformation.`
					);
				output[at] = feature;
			}
		},
		fit: (column, codes, rows, width, index, options, context) =>
			categoricalFit(
				column as Extract<TabularColumn, { kind: 'categorical' }>,
				codes,
				rows,
				width,
				index,
				options as Extract<EffectiveTabularOptions, { kind: 'categorical' }>,
				context
			)
	}
};

/**
 * Learn the frozen transformer from one fitting partition.
 * @param codes - Row-major source codes.
 * @param rowCount - Number of fitting rows.
 * @param options - Transport schema and fitting options.
 * @param context - Optional error location.
 * @returns A fitted transformer.
 * @throws {TrainingError} When inputs are invalid or statistics are non-finite.
 * @internal
 */
export function fitTabularPreprocessor(
	codes: Float64Array,
	rowCount: number,
	options: TabularPreprocessingOptions,
	context?: string
): FittedTabularPreprocessor {
	const schema = validateTabularColumns(options.columns, true) as TabularColumn[],
		effective = resolveTabularOptions(options),
		width = schema.length;
	if (!Number.isSafeInteger(rowCount) || rowCount < 0 || codes.length !== rowCount * width)
		throw invalid('Feature codes do not match the declared row and column counts.');
	const columns: FittedColumn[] = [];
	for (let i = 0; i < width; i++) {
		const c = schema[i]!,
			o = effective[i]!;
		columns.push(handlers[c.kind].fit(c, codes, rowCount, width, i, o, context));
	}
	return FittedTabularPreprocessor.fromValidated({ version: 2, columns });
}

type EffectiveTabularOptions =
	| {
			readonly kind: 'datetime';
			readonly features: readonly TabularDatetimeFeature[];
			readonly timeZone: string;
			readonly weekendDays: readonly number[];
			readonly imputation: TabularNumericImputation;
			readonly missingIndicator: boolean;
			readonly scaling: TabularScaling;
	  }
	| {
			readonly kind: 'numeric';
			readonly imputation: TabularNumericImputation;
			readonly missingIndicator: boolean;
			readonly scaling: TabularScaling;
	  }
	| {
			readonly kind: 'categorical';
			readonly imputation: TabularCategoricalImputation;
			readonly missingIndicator: boolean;
			readonly encoding: TabularOneHotEncoding | TabularOrdinalEncoding;
			readonly scaling?: TabularScaling;
	  };

function optionObject(value: unknown, name: string): Record<string, unknown> {
	if (typeof value !== 'object' || value === null || Array.isArray(value))
		throw invalid(`${name} must be an object.`);
	return value as Record<string, unknown>;
}

function own(object: Record<string, unknown>, key: string): unknown {
	return Object.hasOwn(object, key) ? object[key] : undefined;
}

function optionalObject(value: unknown, name: string): Record<string, unknown> {
	return value === undefined ? {} : optionObject(value, name);
}

function scaling(value: unknown): TabularScaling {
	if (value !== 'none' && value !== 'standard' && value !== 'min-max')
		throw invalid('Invalid tabular scaling.');
	return value;
}

function datetimeOptions(
	defaults: Record<string, unknown>,
	override: Record<string, unknown>
): Extract<EffectiveTabularOptions, { kind: 'datetime' }> {
	const field = (key: string, fallback: unknown): unknown => {
		const value = own(override, key) === undefined ? own(defaults, key) : own(override, key);
		return value === undefined ? fallback : value;
	};
	const features = field('features', ['month-cyclical', 'day-of-week-cyclical', 'elapsed-days']);
	if (
		!Array.isArray(features) ||
		features.length === 0 ||
		Array.from(features).some(
			(value: unknown) =>
				typeof value !== 'string' ||
				!(DATETIME_FEATURES as readonly string[]).includes(value)
		) ||
		new Set(features).size !== features.length
	)
		throw invalid('Invalid datetime features.');
	const timeZone = field('timeZone', 'UTC');
	validateTimeZone(timeZone);
	const weekendDays = field('weekendDays', [6, 7]);
	if (
		!Array.isArray(weekendDays) ||
		weekendDays.length === 0 ||
		Array.from(weekendDays).some(
			(value: unknown) =>
				typeof value !== 'number' || !Number.isInteger(value) || value < 1 || value > 7
		) ||
		new Set(weekendDays).size !== weekendDays.length
	)
		throw invalid('Invalid datetime weekendDays.');
	const fill = imputation(
		field('imputation', { strategy: 'median' }),
		'numeric'
	) as TabularNumericImputation;
	if (
		fill.strategy === 'constant' &&
		(fill.fillValue < DATETIME_MIN || fill.fillValue > DATETIME_MAX)
	)
		throw invalid('Datetime constant fill must be in range.');
	const indicator = field('missingIndicator', false);
	if (typeof indicator !== 'boolean') throw invalid('missingIndicator must be boolean.');
	return Object.freeze({
		kind: 'datetime',
		features: Object.freeze([...features]) as readonly TabularDatetimeFeature[],
		timeZone,
		weekendDays: Object.freeze([...weekendDays]) as readonly number[],
		imputation: fill,
		missingIndicator: indicator,
		scaling: scaling(field('scaling', 'none'))
	});
}

function imputation(
	value: unknown,
	kind: 'numeric' | 'categorical'
): TabularNumericImputation | TabularCategoricalImputation {
	const input = optionObject(value, 'imputation');
	const strategy = own(input, 'strategy');
	if (strategy === 'constant') {
		const fillValue = own(input, 'fillValue');
		if (kind === 'numeric') {
			if (typeof fillValue !== 'number' || !Number.isFinite(fillValue))
				throw invalid('Numeric constant fill must be finite.');
			return Object.freeze({ strategy, fillValue });
		}
		if (!isLabel(fillValue)) throw invalid('Categorical constant fill must be a valid label.');
		return Object.freeze({ strategy, fillValue: normalize(fillValue) });
	}
	if (
		strategy === 'most-frequent' ||
		(kind === 'numeric' && (strategy === 'mean' || strategy === 'median'))
	)
		return Object.freeze({ strategy });
	throw invalid('Invalid tabular imputation strategy.');
}

function encoding(
	value: unknown,
	allowOrdinal: boolean
): TabularOneHotEncoding | TabularOrdinalEncoding {
	const input = optionObject(value, 'encoding');
	const kind = own(input, 'kind');
	if (kind === 'one-hot') {
		const minFrequency = own(input, 'minFrequency');
		const maxCategories = own(input, 'maxCategories');
		const unknown = own(input, 'unknown');
		if (
			minFrequency !== undefined &&
			(typeof minFrequency !== 'number' ||
				!Number.isFinite(minFrequency) ||
				!(minFrequency > 0 && (minFrequency < 1 || Number.isInteger(minFrequency))))
		)
			throw invalid('Invalid minFrequency.');
		if (
			maxCategories !== undefined &&
			(typeof maxCategories !== 'number' ||
				!Number.isInteger(maxCategories) ||
				maxCategories < 2)
		)
			throw invalid('Invalid maxCategories.');
		if (unknown !== undefined && unknown !== 'ignore' && unknown !== 'error')
			throw invalid('Invalid unknown category mode.');
		return Object.freeze({
			kind,
			...(minFrequency === undefined ? {} : { minFrequency }),
			...(maxCategories === undefined ? {} : { maxCategories }),
			...(unknown === undefined ? {} : { unknown })
		});
	}
	if (kind === 'ordinal' && allowOrdinal) {
		if (
			own(input, 'minFrequency') !== undefined ||
			own(input, 'maxCategories') !== undefined ||
			own(input, 'unknown') !== undefined
		)
			throw invalid('Ordinal encoding cannot use one-hot grouping options.');
		const order = validateCategories('order', own(input, 'order'), true)!;
		if (order.length === 0) throw invalid('Ordinal order must not be empty.');
		const unknownValue = own(input, 'unknownValue');
		if (
			unknownValue !== undefined &&
			(typeof unknownValue !== 'number' || !Number.isFinite(unknownValue))
		)
			throw invalid('Ordinal unknownValue must be finite.');
		return Object.freeze({
			kind,
			order: Object.freeze([...order]),
			...(unknownValue === undefined ? {} : { unknownValue })
		});
	}
	throw invalid('Invalid tabular encoding.');
}

/** Resolve and validate all options before reading source data. @internal */
export function resolveTabularOptions(options: unknown): readonly EffectiveTabularOptions[] {
	const input = optionObject(options, 'preprocessing');
	const schema = validateTabularColumns(own(input, 'columns'), true) as TabularColumn[];
	const standardize = own(input, 'standardize');
	if (standardize !== undefined && typeof standardize !== 'boolean')
		throw invalid('preprocessing.standardize must be boolean.');
	const numeric = optionalObject(own(input, 'numeric'), 'numeric');
	const categorical = optionalObject(own(input, 'categorical'), 'categorical');
	const datetime = optionalObject(own(input, 'datetime'), 'datetime');
	const columns = optionalObject(own(input, 'columnOptions'), 'columnOptions');
	if (standardize !== undefined && own(numeric, 'scaling') !== undefined)
		throw invalid('standardize cannot be combined with numeric.scaling.');
	for (const key of Object.keys(columns))
		if (!schema.some((column) => column.name === key))
			throw invalid(`Unknown column option ${JSON.stringify(key)}.`);
	// Validate kind defaults even when the schema has no column of that kind.
	datetimeOptions(datetime, {});
	if (own(numeric, 'imputation') !== undefined) imputation(own(numeric, 'imputation'), 'numeric');
	if (own(categorical, 'imputation') !== undefined)
		imputation(own(categorical, 'imputation'), 'categorical');
	if (own(numeric, 'scaling') !== undefined) scaling(own(numeric, 'scaling'));
	if (own(categorical, 'encoding') !== undefined) encoding(own(categorical, 'encoding'), false);
	for (const defaults of [numeric, categorical])
		if (
			own(defaults, 'missingIndicator') !== undefined &&
			typeof own(defaults, 'missingIndicator') !== 'boolean'
		)
			throw invalid('missingIndicator must be boolean.');
	return Object.freeze(
		schema.map((column) => {
			let defaults: Record<string, unknown>;
			switch (column.kind) {
				case 'numeric':
					defaults = numeric;
					break;
				case 'datetime':
					defaults = datetime;
					break;
				case 'categorical':
					defaults = categorical;
					break;
				default: {
					const exhaustive: never = column;
					return exhaustive;
				}
			}
			const hasOverride = Object.prototype.propertyIsEnumerable.call(columns, column.name);
			const override = hasOverride ? optionObject(columns[column.name], 'column option') : {};
			if (hasOverride && own(override, 'kind') !== column.kind)
				throw invalid(`Column ${JSON.stringify(column.name)} kind mismatch.`);
			if (column.kind === 'datetime') return datetimeOptions(defaults, override);
			const field = (key: string) =>
				own(override, key) === undefined ? own(defaults, key) : own(override, key);
			const fallback = (value: unknown, defaultValue: unknown) =>
				value === undefined ? defaultValue : value;
			const indicator = fallback(field('missingIndicator'), false);
			if (typeof indicator !== 'boolean') throw invalid('missingIndicator must be boolean.');
			const fill = imputation(
				fallback(field('imputation'), {
					strategy: column.kind === 'numeric' ? 'mean' : 'most-frequent'
				}),
				column.kind
			);
			if (column.kind === 'numeric')
				return Object.freeze({
					kind: 'numeric' as const,
					imputation: fill as TabularNumericImputation,
					missingIndicator: indicator,
					scaling: scaling(fallback(field('scaling'), standardize ? 'standard' : 'none'))
				});
			const coder = encoding(fallback(field('encoding'), { kind: 'one-hot' }), true);
			const scale = own(override, 'scaling');
			if (coder.kind === 'one-hot' && scale !== undefined)
				throw invalid('One-hot encoding cannot be scaled.');
			if (coder.kind === 'ordinal') {
				const keys = new Set(coder.order.map(labelKey));
				if (column.categories.some((label) => !keys.has(labelKey(label))))
					throw invalid(
						`Ordinal order for ${JSON.stringify(column.name)} omits a transport category.`
					);
				if (fill.strategy === 'constant' && !keys.has(labelKey(fill.fillValue)))
					throw invalid('Ordinal order omits the constant fill.');
			}
			return Object.freeze({
				kind: 'categorical' as const,
				imputation: fill as TabularCategoricalImputation,
				missingIndicator: indicator,
				encoding: coder,
				...(scale === undefined ? {} : { scaling: scaling(scale) })
			});
		})
	);
}

/**
 * Validate an opt-in preprocessing option against the declared source width.
 *
 * @param options - The `preprocessing` value as submitted.
 * @param featureCount - Declared feature count of the data it describes.
 * @returns Nothing when the schema is usable.
 * @throws {TrainingError} With `invalid-request` for invalid options or mismatched width.
 * @internal
 */
export function assertTabularOptions(options: unknown, featureCount: number): void {
	const resolved = resolveTabularOptions(options);
	if (resolved.length !== featureCount)
		throw invalid(
			`preprocessing declares ${resolved.length} source columns but featureCount is ${featureCount}.`
		);
}

/**
 * Reject an own `preprocessing` property on a PCA pipeline's embedded estimator.
 *
 * @param estimator - The embedded estimator exactly as submitted.
 * @returns Nothing when the estimator carries no schema of its own.
 * @throws {TrainingError} With `invalid-request`, even when the property value is `undefined`.
 * @internal
 */
export function assertNoEmbeddedPreprocessing(estimator: unknown): void {
	if (
		typeof estimator === 'object' &&
		estimator !== null &&
		Object.prototype.hasOwnProperty.call(estimator, 'preprocessing')
	)
		throw invalid(
			'preprocessing belongs to the outer request, not its embedded pipeline estimator.'
		);
}
