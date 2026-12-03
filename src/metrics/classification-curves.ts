import type { ClassificationLabel } from '../types';
import { compareClassificationLabels } from './labels';

type Labels = readonly ClassificationLabel[] | Uint32Array | Float32Array | Float64Array;
type Values = readonly number[] | Float32Array | Float64Array;
export interface BinaryCurveOptions {
	readonly classLabels?: readonly ClassificationLabel[];
	readonly positiveLabel?: ClassificationLabel;
}
export interface CurveUnavailable {
	readonly available: false;
	readonly reason: 'single-class';
}
export interface RocCurveResult {
	readonly fpr: Float64Array;
	readonly tpr: Float64Array;
	readonly thresholds: Float64Array;
}
export interface PrecisionRecallCurveResult {
	readonly precision: Float64Array;
	readonly recall: Float64Array;
	readonly thresholds: Float64Array;
}
export interface OneVsRestClassCurves {
	readonly label: ClassificationLabel;
	readonly roc: RocCurveResult | CurveUnavailable;
	readonly precisionRecall: PrecisionRecallCurveResult | CurveUnavailable;
}
export interface CalibrationCurveResult {
	readonly meanPredicted: Float64Array;
	readonly observed: Float64Array;
	readonly count: Uint32Array;
	readonly expectedCalibrationError: number;
}
export type CalibrationCurveOptions =
	| (BinaryCurveOptions & {
			readonly nBins: number;
			readonly strategy: 'uniform';
			readonly mode?: 'binary';
	  })
	| {
			readonly nBins: number;
			readonly strategy: 'uniform';
			readonly mode: 'top-label';
			readonly classLabels: readonly ClassificationLabel[];
	  };
export interface BinaryThresholdSweepResult {
	readonly thresholds: Float64Array;
	readonly tpr: Float64Array;
	readonly fpr: Float64Array;
	readonly fnr: Float64Array;
	readonly tnr: Float64Array;
	readonly tp: Uint32Array;
	readonly fp: Uint32Array;
	readonly tn: Uint32Array;
	readonly fn: Uint32Array;
}
const unavailable: CurveUnavailable = { available: false, reason: 'single-class' };
const maxCount = 2 ** 32 - 1;
function fail(): never {
	throw new RangeError('Invalid classification curve input.');
}
function validLabel(value: unknown): value is ClassificationLabel {
	return (
		typeof value === 'boolean' ||
		typeof value === 'string' ||
		(typeof value === 'number' && Number.isFinite(value))
	);
}
function axis(
	labels: readonly ClassificationLabel[],
	min: number,
	max = 4096
): ClassificationLabel[] {
	if (
		!Array.isArray(labels) ||
		labels.length < min ||
		labels.length > max ||
		Array.from(labels).some((x) => !validLabel(x)) ||
		new Set(labels).size !== labels.length
	)
		fail();
	return [...labels];
}
function truthValues(y: Labels): ClassificationLabel[] {
	if (
		!(
			Array.isArray(y) ||
			y instanceof Uint32Array ||
			y instanceof Float32Array ||
			y instanceof Float64Array
		) ||
		!Number.isSafeInteger(y.length) ||
		!y.length ||
		y.length > maxCount
	)
		fail();
	const result = Array.from(y);
	if (result.some((x) => !validLabel(x))) fail();
	return result;
}
function optionsObject(options: unknown, keys: readonly string[]): void {
	if (
		options === null ||
		typeof options !== 'object' ||
		Array.isArray(options) ||
		Object.keys(options).some((k) => !keys.includes(k))
	)
		fail();
}
function binary(
	y: ClassificationLabel[],
	options: BinaryCurveOptions
): { positive: ClassificationLabel | undefined; positives: number } {
	optionsObject(options, ['classLabels', 'positiveLabel']);
	let labels =
		options.classLabels === undefined
			? [...new Set(y)].sort(compareClassificationLabels)
			: axis(options.classLabels, 2, 2);
	if (labels.length > 2 || y.some((x) => !labels.includes(x))) fail();
	const specified = options.positiveLabel;
	if (specified !== undefined && !validLabel(specified)) fail();
	if (specified !== undefined && labels.length === 2 && !labels.includes(specified)) fail();
	if (specified !== undefined && labels.length === 1 && !labels.includes(specified))
		labels = [...labels, specified];
	const positive = specified ?? (labels.length === 2 ? labels[1] : undefined);
	return { positive, positives: y.reduce<number>((n, x) => n + Number(x === positive), 0) };
}
function values(v: Values, n: number, probability = false): Float64Array {
	if (
		!(Array.isArray(v) || v instanceof Float32Array || v instanceof Float64Array) ||
		v.length !== n ||
		Array.from(v).some((x) => typeof x !== 'number')
	)
		fail();
	const out = Float64Array.from(v);
	for (const x of out) if (!Number.isFinite(x) || (probability && (x < 0 || x > 1))) fail();
	return out;
}
function groups(
	y: ClassificationLabel[],
	scores: Float64Array,
	positive: ClassificationLabel
): { score: number; tp: number; fp: number }[] {
	const order = Uint32Array.from({ length: y.length }, (_, i) => i);
	order.sort((a, b) => scores[b]! - scores[a]!);
	const result: { score: number; tp: number; fp: number }[] = [];
	let tp = 0,
		fp = 0;
	for (let i = 0; i < order.length;) {
		const score = scores[order[i]!]!;
		let j = i;
		while (j < order.length && scores[order[j]!] === score) {
			if (y[order[j]!] === positive) tp++;
			else fp++;
			j++;
		}
		result.push({ score, tp, fp });
		i = j;
	}
	return result;
}
/** Compute a binary ROC curve with inclusive score thresholds.
 * @param yTrue - Truth labels.
 * @param positiveScores - Ranking scores.
 * @param options - Class axis and positive label.
 * @returns Curve points or single-class unavailability.
 * @throws {RangeError} If inputs are invalid.
 * @example
 * ```ts
 * rocCurve([0, 1], [0.1, 0.9]);
 * ```
 */
export function rocCurve(
	yTrue: Labels,
	positiveScores: Values,
	options: BinaryCurveOptions = {}
): RocCurveResult | CurveUnavailable {
	const y = truthValues(yTrue),
		scores = values(positiveScores, y.length),
		b = binary(y, options);
	if (b.positive === undefined) return unavailable;
	if (!b.positives || b.positives === y.length) return unavailable;
	const g = groups(y, scores, b.positive),
		n = y.length - b.positives;
	return {
		thresholds: Float64Array.from([Infinity, ...g.map((x) => x.score)]),
		tpr: Float64Array.from([0, ...g.map((x) => x.tp / b.positives)]),
		fpr: Float64Array.from([0, ...g.map((x) => x.fp / n)])
	};
}
/** Compute an inclusive binary precision-recall curve.
 * @param yTrue - Truth labels.
 * @param positiveScores - Ranking scores.
 * @param options - Class axis and positive label.
 * @returns Curve points or single-class unavailability.
 * @throws {RangeError} If inputs are invalid.
 * @example
 * ```ts
 * precisionRecallCurve([0, 1], [0.1, 0.9]);
 * ```
 */
export function precisionRecallCurve(
	yTrue: Labels,
	positiveScores: Values,
	options: BinaryCurveOptions = {}
): PrecisionRecallCurveResult | CurveUnavailable {
	const y = truthValues(yTrue),
		scores = values(positiveScores, y.length),
		b = binary(y, options);
	if (b.positive === undefined || !b.positives || b.positives === y.length) return unavailable;
	const g = groups(y, scores, b.positive).reverse();
	return {
		thresholds: Float64Array.from(g.map((x) => x.score)),
		precision: Float64Array.from([...g.map((x) => x.tp / (x.tp + x.fp)), 1]),
		recall: Float64Array.from([...g.map((x) => x.tp / b.positives), 0])
	};
}
function matrix(
	y: ClassificationLabel[],
	probabilities: Float32Array | Float64Array,
	labels: readonly ClassificationLabel[]
): Float64Array {
	if (!(probabilities instanceof Float32Array || probabilities instanceof Float64Array)) fail();
	const a = axis(labels, 2, maxCount);
	if (y.some((x) => !a.includes(x))) fail();
	const p = values(probabilities, y.length * a.length, true);
	for (let r = 0; r < y.length; r++) {
		let sum = 0;
		for (let c = 0; c < a.length; c++) sum += p[r * a.length + c]!;
		if (Math.abs(sum - 1) > 1e-6) fail();
	}
	return p;
}
/** Compute one-versus-rest curves in class-axis order.
 * @param yTrue - Truth labels.
 * @param probabilities - Row-major probabilities.
 * @param options - Class axis.
 * @returns Curves for each class.
 * @throws {RangeError} If inputs are invalid.
 * @example
 * ```ts
 * oneVsRestCurves([0, 1], new Float64Array([0.8, 0.2, 0.1, 0.9]), { classLabels: [0, 1] });
 * ```
 */
export function oneVsRestCurves(
	yTrue: Labels,
	probabilities: Float32Array | Float64Array,
	options: { readonly classLabels: readonly ClassificationLabel[] }
): OneVsRestClassCurves[] {
	optionsObject(options, ['classLabels']);
	const y = truthValues(yTrue),
		p = matrix(y, probabilities, options.classLabels),
		labels = options.classLabels;
	return labels.map((label, c) => {
		const scores = Float64Array.from({ length: y.length }, (_, r) => p[r * labels.length + c]!);
		const membership = y.map((x) => x === label);
		return {
			label,
			roc: rocCurve(membership, scores, { classLabels: [false, true] }),
			precisionRecall: precisionRecallCurve(membership, scores, {
				classLabels: [false, true]
			})
		};
	});
}
/** Compute uniform-bin calibration and expected calibration error.
 * @param yTrue - Truth labels.
 * @param probabilities - Positive probabilities or row-major matrix.
 * @param options - Mode, axis and bin count.
 * @returns Calibration bins or binary single-class unavailability.
 * @throws {RangeError} If inputs are invalid.
 * @example
 * ```ts
 * calibrationCurve([0, 1], [0.1, 0.9], { nBins: 2, strategy: 'uniform' });
 * ```
 */
export function calibrationCurve(
	yTrue: Labels,
	probabilities: Values,
	options: BinaryCurveOptions & {
		readonly nBins: number;
		readonly strategy: 'uniform';
		readonly mode?: 'binary';
	}
): CalibrationCurveResult | CurveUnavailable;
export function calibrationCurve(
	yTrue: Labels,
	probabilities: Float32Array | Float64Array,
	options: Extract<CalibrationCurveOptions, { mode: 'top-label' }>
): CalibrationCurveResult;
export function calibrationCurve(
	yTrue: Labels,
	probabilities: Float32Array | Float64Array,
	options: CalibrationCurveOptions
): CalibrationCurveResult | CurveUnavailable;
export function calibrationCurve(
	yTrue: Labels,
	probabilities: Values,
	options: CalibrationCurveOptions
): CalibrationCurveResult | CurveUnavailable {
	optionsObject(options, ['classLabels', 'positiveLabel', 'nBins', 'strategy', 'mode']);
	if (
		options.strategy !== 'uniform' ||
		(options.mode !== undefined && options.mode !== 'binary' && options.mode !== 'top-label') ||
		!Number.isInteger(options.nBins) ||
		options.nBins < 1 ||
		options.nBins > maxCount
	)
		fail();
	const y = truthValues(yTrue);
	let p: Float64Array, success: Uint8Array;
	if (options.mode === 'top-label') {
		if (
			!(probabilities instanceof Float32Array || probabilities instanceof Float64Array) ||
			'positiveLabel' in options
		)
			fail();
		const labels = options.classLabels,
			m = matrix(y, probabilities, labels);
		p = new Float64Array(y.length);
		success = new Uint8Array(y.length);
		for (let r = 0; r < y.length; r++) {
			let best = 0;
			for (let c = 1; c < labels.length; c++)
				if (m[r * labels.length + c]! > m[r * labels.length + best]!) best = c;
			p[r] = m[r * labels.length + best]!;
			success[r] = Number(y[r] === labels[best]);
		}
	} else {
		p = values(probabilities, y.length, true);
		const b = binary(y, {
			classLabels: options.classLabels,
			positiveLabel: options.positiveLabel
		});
		if (b.positive === undefined) return unavailable;
		success = Uint8Array.from(y, (x) => Number(x === b.positive));
	}
	let count: Uint32Array, mean: Float64Array, observed: Float64Array;
	try {
		count = new Uint32Array(options.nBins);
		mean = new Float64Array(options.nBins);
		observed = new Float64Array(options.nBins);
	} catch {
		return fail();
	}
	for (let i = 0; i < y.length; i++) {
		let bin = Math.min(options.nBins - 1, Math.floor(p[i]! * options.nBins));
		if (bin + 1 < options.nBins && p[i]! >= (bin + 1) / options.nBins) bin++;
		else if (bin > 0 && p[i]! < bin / options.nBins) bin--;
		count[bin]!++;
		mean[bin]! += p[i]!;
		observed[bin]! += success[i]!;
	}
	let ece = 0;
	for (let i = 0; i < count.length; i++) {
		if (count[i] === 0) {
			mean[i] = NaN;
			observed[i] = NaN;
		} else {
			mean[i]! /= count[i]!;
			observed[i]! /= count[i]!;
			ece += (count[i]! / y.length) * Math.abs(mean[i]! - observed[i]!);
		}
	}
	return { meanPredicted: mean, observed, count, expectedCalibrationError: ece };
}
/** Count truth-by-prediction entries in a dense matrix.
 * @param yTrue - Truth labels.
 * @param yPred - Predicted labels.
 * @param options - Class axis.
 * @returns Row-major counts.
 * @throws {RangeError} If inputs are invalid.
 * @example
 * ```ts
 * confusionMatrix([0, 1], [0, 0], { classLabels: [0, 1] });
 * ```
 */
export function confusionMatrix(
	yTrue: Labels,
	yPred: Labels,
	options: { readonly classLabels: readonly ClassificationLabel[] }
): Uint32Array {
	optionsObject(options, ['classLabels']);
	const y = truthValues(yTrue),
		pred = truthValues(yPred),
		labels = axis(options.classLabels, 1);
	if (y.length !== pred.length) fail();
	const lookup = new Map(labels.map((x, i) => [x, i]));
	const result = new Uint32Array(labels.length ** 2);
	for (let i = 0; i < y.length; i++) {
		const t = lookup.get(y[i]!),
			p = lookup.get(pred[i]!);
		if (t === undefined || p === undefined) fail();
		result[t * labels.length + p]!++;
	}
	return result;
}
/** Evaluate caller-selected inclusive binary thresholds.
 * @param yTrue - Truth labels.
 * @param positiveScores - Ranking scores.
 * @param thresholds - Thresholds, including infinite sentinels.
 * @param options - Class axis and positive label.
 * @returns Counts and rates in threshold order, or single-class unavailability.
 * @throws {RangeError} If inputs are invalid.
 * @example
 * ```ts
 * binaryThresholdSweep([0, 1], [0.1, 0.9], [0.5]);
 * ```
 */
export function binaryThresholdSweep(
	yTrue: Labels,
	positiveScores: Values,
	thresholds: Values,
	options: BinaryCurveOptions = {}
): BinaryThresholdSweepResult | CurveUnavailable {
	const y = truthValues(yTrue),
		s = values(positiveScores, y.length),
		b = binary(y, options);
	if (
		!(
			Array.isArray(thresholds) ||
			thresholds instanceof Float32Array ||
			thresholds instanceof Float64Array
		) ||
		!Number.isSafeInteger(thresholds.length) ||
		thresholds.length > maxCount ||
		Array.from(thresholds).some((x) => typeof x !== 'number' || Number.isNaN(x))
	)
		fail();
	const ts = Float64Array.from(thresholds);
	if (b.positive === undefined || !b.positives || b.positives === y.length) return unavailable;
	const g = groups(y, s, b.positive),
		n = y.length - b.positives,
		tp = new Uint32Array(ts.length),
		fp = new Uint32Array(ts.length),
		tn = new Uint32Array(ts.length),
		fn = new Uint32Array(ts.length),
		tpr = new Float64Array(ts.length),
		fpr = new Float64Array(ts.length),
		fnr = new Float64Array(ts.length),
		tnr = new Float64Array(ts.length);
	for (let i = 0; i < ts.length; i++) {
		let lo = 0,
			hi = g.length;
		while (lo < hi) {
			const mid = Math.floor((lo + hi) / 2);
			if (g[mid]!.score >= ts[i]!) lo = mid + 1;
			else hi = mid;
		}
		const entry = lo ? g[lo - 1] : undefined;
		tp[i] = entry?.tp ?? 0;
		fp[i] = entry?.fp ?? 0;
		fn[i] = b.positives - tp[i]!;
		tn[i] = n - fp[i]!;
		tpr[i] = tp[i]! / b.positives;
		fnr[i] = fn[i]! / b.positives;
		fpr[i] = fp[i]! / n;
		tnr[i] = tn[i]! / n;
	}
	return { thresholds: ts, tp, fp, tn, fn, tpr, fpr, fnr, tnr };
}
