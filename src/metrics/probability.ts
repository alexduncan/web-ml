import type { ClassificationLabel, NumericTensorInput } from '../types';

type MetricArray = readonly number[] | readonly number[][] | NumericTensorInput;
type Truth = readonly ClassificationLabel[] | readonly number[][] | NumericTensorInput;
interface Matrix {
	rows: number;
	columns: number;
	values: Float64Array;
	vector: boolean;
}

function matrix(input: MetricArray): Matrix {
	if ('shape' in input) {
		if (
			(input.ndim !== 1 && input.ndim !== 2) ||
			input.shape.length !== input.ndim ||
			input.shape.some((x) => !Number.isSafeInteger(x) || x <= 0)
		)
			throw new Error('Invalid tensor dimensions.');
		const rows = input.shape[0]!,
			columns = input.ndim === 1 ? 1 : input.shape[1]!;
		if (!Number.isSafeInteger(rows * columns) || input.size !== rows * columns)
			throw new Error('Inconsistent tensor size.');
		const values = new Float64Array(input.size);
		for (let i = 0; i < values.length; i++) {
			const value = input.iget(i);
			if (typeof value !== 'number' && typeof value !== 'bigint')
				throw new Error('Complex values are unsupported.');
			values[i] = Number(value);
			if (!Number.isFinite(values[i]))
				throw new Error('Values must be finite and non-negative.');
		}
		return { rows, columns, values, vector: input.ndim === 1 };
	}
	if (!input.length) throw new Error('Input must not be empty.');
	if (Array.isArray(input[0])) {
		const rows = input as readonly number[][],
			columns = rows[0]!.length;
		if (!columns || rows.some((row) => !Array.isArray(row) || row.length !== columns))
			throw new Error('Invalid matrix shape.');
		const values = new Float64Array(rows.length * columns);
		for (let row = 0; row < rows.length; row++)
			for (let column = 0; column < columns; column++)
				values[row * columns + column] = rows[row]![column]!;
		if (values.some((v) => !Number.isFinite(v)))
			throw new Error('Values must be finite and non-negative.');
		return { rows: rows.length, columns, values, vector: false };
	}
	const values = Float64Array.from(input as readonly number[]);
	if (values.some((v) => !Number.isFinite(v)))
		throw new Error('Values must be finite and non-negative.');
	return { rows: values.length, columns: 1, values, vector: true };
}

/** @internal */
export function probabilityLoss(
	yTrue: Truth,
	yPred: MetricArray,
	options: { labels?: ClassificationLabel[]; eps?: number; multiLabel?: boolean },
	kind: 'log' | 'brier'
): number {
	let pred = matrix(yPred);
	const vectorProbabilities = pred.vector;
	if (options.multiLabel && pred.vector)
		throw new Error('Multi-label probabilities must be a matrix.');
	if (pred.vector) {
		const values = new Float64Array(pred.rows * 2);
		for (let i = 0; i < pred.rows; i++) {
			const p = pred.values[i]!;
			values[2 * i] = 1 - p;
			values[2 * i + 1] = p;
		}
		pred = { rows: pred.rows, columns: 2, values, vector: false };
	}
	for (let row = 0; row < pred.rows; row++) {
		let sum = 0;
		for (let column = 0; column < pred.columns; column++) {
			const value = pred.values[row * pred.columns + column]!;
			if (value < 0 || (options.multiLabel && value > 1))
				throw new Error('Probabilities must be finite and non-negative.');
			sum += value;
		}
		if (!options.multiLabel && (!Number.isFinite(sum) || sum <= 0))
			throw new Error('Each probability row must have a finite positive sum.');
	}
	let truth: Matrix;
	if ('shape' in yTrue || Array.isArray(yTrue[0])) truth = matrix(yTrue as MetricArray);
	else {
		const raw = yTrue as readonly ClassificationLabel[];
		const labels =
			options.labels ??
			(vectorProbabilities
				? [0, 1]
				: [...new Set(raw)].sort((a, b) => String(a).localeCompare(String(b))));
		if (labels.length !== pred.columns || new Set(labels).size !== labels.length)
			throw new Error('Invalid probability class vocabulary.');
		const values = new Float64Array(raw.length * labels.length);
		for (let i = 0; i < raw.length; i++) {
			const index = labels.indexOf(raw[i]!);
			if (index < 0) throw new Error('Unknown truth label.');
			values[i * labels.length + index] = 1;
		}
		truth = { rows: raw.length, columns: labels.length, values, vector: false };
	}
	if (truth.vector && !options.multiLabel) {
		const labels =
			options.labels ??
			(vectorProbabilities
				? [0, 1]
				: [...new Set(truth.values)].sort((a, b) => String(a).localeCompare(String(b))));
		if (labels.length !== pred.columns || new Set(labels).size !== labels.length)
			throw new Error('Invalid probability class vocabulary.');
		const values = new Float64Array(truth.rows * labels.length);
		for (let i = 0; i < truth.rows; i++) {
			const v = truth.values[i]!;
			const index = labels.indexOf(v);
			if (index < 0) throw new Error('Unknown truth label.');
			values[i * labels.length + index] = 1;
		}
		truth = { rows: truth.rows, columns: labels.length, values, vector: false };
	}
	if (
		truth.rows !== pred.rows ||
		truth.columns !== pred.columns ||
		(options.multiLabel && (truth.vector || pred.vector))
	)
		throw new Error('Target and probability shapes differ.');
	const eps = options.eps ?? 1e-15;
	if (!(eps > 0 && eps < 0.5)) throw new Error('Invalid epsilon.');
	let total = 0;
	for (let row = 0; row < pred.rows; row++) {
		let sum = 0,
			truthSum = 0;
		for (let c = 0; c < pred.columns; c++) {
			const t = truth.values[row * pred.columns + c]!,
				p = pred.values[row * pred.columns + c]!;
			if (t !== 0 && t !== 1) throw new Error('Invalid indicator.');
			if (p < 0 || (options.multiLabel && p > 1))
				throw new Error('Probabilities must be finite and non-negative.');
			sum += p;
			truthSum += t;
		}
		if (!options.multiLabel && (!Number.isFinite(sum) || sum <= 0 || truthSum !== 1))
			throw new Error(
				'Each probability row must have a finite positive sum and one positive target.'
			);
		for (let c = 0; c < pred.columns; c++) {
			const t = truth.values[row * pred.columns + c]!,
				p = pred.values[row * pred.columns + c]! / (options.multiLabel ? 1 : sum);
			const clipped = Math.max(eps, Math.min(1 - eps, p));
			if (kind === 'log')
				total -= options.multiLabel
					? t * Math.log(clipped) + (1 - t) * Math.log(1 - clipped)
					: t * Math.log(clipped);
			else if (options.multiLabel || pred.columns !== 2 || c === 1) total += (p - t) ** 2;
		}
	}
	return total / (options.multiLabel ? pred.rows * pred.columns : pred.rows);
}
