import { TrainingError } from './errors';
import type { TabularDatetimeFeature, TabularDatetimeOutput } from './tabular-preprocessing';

export const DATETIME_MIN = -62135510400000;
export const DATETIME_MAX = 253402214399999;
export const DATETIME_FEATURES = [
	'year',
	'month',
	'day-of-month',
	'day-of-week',
	'hour',
	'month-cyclical',
	'day-of-week-cyclical',
	'hour-cyclical',
	'elapsed-days',
	'is-weekend'
] as const;
export const DATETIME_OUTPUTS = [
	'year',
	'month',
	'day-of-month',
	'day-of-week',
	'hour',
	'month-sin',
	'month-cos',
	'day-of-week-sin',
	'day-of-week-cos',
	'hour-sin',
	'hour-cos',
	'elapsed-days',
	'is-weekend'
] as const;

/** Validate a named time zone. @internal */
export function validateTimeZone(zone: unknown): asserts zone is string {
	if (typeof zone !== 'string' || !/^[A-Za-z]/.test(zone))
		throw new TrainingError('invalid-request', 'Invalid datetime timeZone.');
	try {
		new Intl.DateTimeFormat('en-US', { timeZone: zone });
	} catch {
		throw new TrainingError('invalid-request', 'Invalid datetime timeZone.');
	}
}

export type CalendarParts = {
	year: number;
	month: number;
	day: number;
	weekday: number;
	hour: number;
};
export type DatetimeContext = {
	formatter: Intl.DateTimeFormat | undefined;
	memo: Map<number, CalendarParts>;
};
let memoCap = 65536;
let memoObserver: ((sizes: readonly number[]) => void) | undefined;

/** Internal test seam for memo bounds. */
export function setDatetimeMemoTestOptions(
	cap = 65536,
	observer?: (sizes: readonly number[]) => void
): void {
	memoCap = cap;
	memoObserver = observer;
}

export function reportDatetimeMemos(contexts: readonly (DatetimeContext | undefined)[]): void {
	memoObserver?.(
		contexts
			.filter((item): item is DatetimeContext => item !== undefined)
			.map((item) => item.memo.size)
	);
}

export function createDatetimeContext(zone: string): DatetimeContext {
	return {
		formatter:
			zone === 'UTC'
				? undefined
				: new Intl.DateTimeFormat('en-US', {
						timeZone: zone,
						hourCycle: 'h23',
						year: 'numeric',
						month: 'numeric',
						day: 'numeric',
						hour: 'numeric',
						minute: 'numeric',
						second: 'numeric'
					}),
		memo: new Map()
	};
}

export function calendarParts(instant: number, context: DatetimeContext): CalendarParts {
	const key = Math.floor(instant);
	const cached = context.memo.get(key);
	if (cached) return cached;
	let year: number, month: number, day: number, hour: number;
	if (!context.formatter) {
		const date = new Date(key);
		year = date.getUTCFullYear();
		month = date.getUTCMonth() + 1;
		day = date.getUTCDate();
		hour = date.getUTCHours();
	} else {
		const fields = context.formatter.formatToParts(key);
		const get = (type: Intl.DateTimeFormatPartTypes) =>
			Number(fields.find((part) => part.type === type)?.value);
		year = get('year');
		month = get('month');
		day = get('day');
		hour = get('hour');
	}
	const date = new Date(0);
	date.setUTCFullYear(year, month - 1, day);
	const result = { year, month, day, weekday: ((date.getUTCDay() + 6) % 7) + 1, hour };
	if (context.memo.size >= memoCap) context.memo.clear();
	context.memo.set(key, result);
	return result;
}

export function datetimeOutputs(
	features: readonly TabularDatetimeFeature[]
): TabularDatetimeOutput[] {
	const wanted = new Set(features);
	return DATETIME_OUTPUTS.filter((output) => {
		if (output === 'month-sin' || output === 'month-cos') return wanted.has('month-cyclical');
		if (output === 'day-of-week-sin' || output === 'day-of-week-cos')
			return wanted.has('day-of-week-cyclical');
		if (output === 'hour-sin' || output === 'hour-cos') return wanted.has('hour-cyclical');
		return wanted.has(output);
	});
}

export function datetimeValue(
	output: TabularDatetimeOutput,
	instant: number,
	reference: number | null,
	weekendDays: readonly number[],
	context: DatetimeContext
): number {
	if (output === 'elapsed-days') return (instant - reference!) / 86400000;
	const c = calendarParts(instant, context);
	switch (output) {
		case 'year':
			return c.year;
		case 'month':
			return c.month;
		case 'day-of-month':
			return c.day;
		case 'day-of-week':
			return c.weekday;
		case 'hour':
			return c.hour;
		case 'is-weekend':
			return weekendDays.includes(c.weekday) ? 1 : 0;
		case 'month-sin':
			return Math.sin((2 * Math.PI * (c.month - 1)) / 12);
		case 'month-cos':
			return Math.cos((2 * Math.PI * (c.month - 1)) / 12);
		case 'day-of-week-sin':
			return Math.sin((2 * Math.PI * (c.weekday - 1)) / 7);
		case 'day-of-week-cos':
			return Math.cos((2 * Math.PI * (c.weekday - 1)) / 7);
		case 'hour-sin':
			return Math.sin((2 * Math.PI * c.hour) / 24);
		case 'hour-cos':
			return Math.cos((2 * Math.PI * c.hour) / 24);
	}
}

export function clampDatetimeMean(value: number): number {
	return Math.max(DATETIME_MIN, Math.min(DATETIME_MAX, value));
}
