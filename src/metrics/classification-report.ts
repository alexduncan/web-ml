import type { ClassificationLabel } from '../types';
import { classificationDiagnostics, MAX_DIAGNOSTIC_CLASSES } from './diagnostics';
import { compareClassificationLabels } from './labels';
import { rankBinary } from './ranking';
import type {
	ClassificationEvaluationInput,
	ClassificationMetrics,
	MetricUnavailableReason,
	MetricValue
} from './types';

const unavailable = <T>(reason: MetricUnavailableReason): MetricValue<T> => ({
	available: false,
	reason
});
const available = <T>(value: T): MetricValue<T> => ({ available: true, value });
const ratio = (a: number, b: number): number => (b ? a / b : 0);
const mcc = (tp: number, fp: number, fn: number, tn: number): number =>
	ratio(tp * tn - fp * fn, Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)));

/**
 * Evaluate decoded class labels or row-major multi-label indicators.
 * @param input - Truth, predictions, fitted class order and optional scores.
 * @returns A classification report.
 * @throws {Error} If the inputs or their shapes are invalid.
 * @example
 * ```ts
 * const report = evaluateClassification({ task: 'single-label', classes: [0, 1], yTrue: [0, 1], yPred: [0, 1] });
 * console.log(report.accuracy); // 1
 * ```
 */
export function evaluateClassification(
	input: ClassificationEvaluationInput
): ClassificationMetrics {
	return evaluateClassificationInternal(input);
}

/** @internal */
export function evaluateClassificationInternal(
	input: ClassificationEvaluationInput,
	requiredMetrics: readonly ('rocAuc' | 'averagePrecision')[] = []
): ClassificationMetrics {
	const { classes } = input;
	if (
		!classes.length ||
		new Set(classes).size !== classes.length ||
		classes.length > MAX_DIAGNOSTIC_CLASSES
	)
		throw new Error('Invalid class vocabulary.');
	for (const value of classes) compareClassificationLabels(value, value);
	const k = classes.length;
	const multi = input.task === 'multi-label';
	const n = multi ? input.yTrue.length / k : input.yTrue.length;
	if (!Number.isInteger(n) || !n || input.yPred.length !== input.yTrue.length)
		throw new Error('Invalid classification input shape.');
	const labels = [...classes];
	let unseen: ClassificationLabel[] = [];
	if (!multi) {
		for (const label of input.yTrue) compareClassificationLabels(label, label);
		for (const label of input.yPred) compareClassificationLabels(label, label);
		if (input.yPred.some((label) => !classes.includes(label)))
			throw new Error('Predicted label is outside classes.');
		unseen = [...new Set(input.yTrue.filter((label) => !classes.includes(label)))].sort(
			compareClassificationLabels
		);
		labels.push(...unseen);
		if (labels.length > MAX_DIAGNOSTIC_CLASSES) throw new RangeError('Too many classes.');
	} else {
		for (const v of input.yTrue)
			if (v !== 0 && v !== 1) throw new Error('Indicators must be binary.');
		for (const v of input.yPred)
			if (v !== 0 && v !== 1) throw new Error('Indicators must be binary.');
	}
	const width = labels.length;
	const counts = new Uint32Array(width * 4);
	let correct = 0;
	let matrix: Uint32Array = new Uint32Array(0);
	let support: Uint32Array = new Uint32Array(width);
	if (multi) {
		for (let row = 0; row < n; row++) {
			let exact = true;
			for (let c = 0; c < k; c++) {
				const t = input.yTrue[row * k + c]!,
					p = input.yPred[row * k + c]!;
				if (t !== p) exact = false;
				counts[c * 4 + (t ? (p ? 0 : 2) : p ? 1 : 3)]!++;
				if (t) support[c]!++;
			}
			if (exact) correct++;
		}
	} else {
		const diag = classificationDiagnostics(input.yTrue, input.yPred, labels);
		matrix = diag.confusionMatrix;
		support = diag.support;
		correct = diag.accuracy * n;
		for (let c = 0; c < width; c++) {
			const tp = matrix[c * width + c]!,
				fn = support[c]! - tp,
				fp = diag.predictedCount[c]! - tp;
			counts.set([tp, fp, fn, n - tp - fp - fn], c * 4);
		}
	}
	const precision = new Float32Array(width),
		recall = new Float32Array(width),
		f1 = new Float32Array(width),
		tnr = new Float32Array(width),
		fpr = new Float32Array(width),
		fnr = new Float32Array(width),
		correlations = new Float32Array(width);
	let pSum = 0,
		rSum = 0,
		fSum = 0,
		mSum = 0,
		labelCorrect = 0;
	for (let c = 0; c < width; c++) {
		const [tp, fp, fn, tn] = counts.subarray(c * 4, c * 4 + 4) as Uint32Array;
		const p = ratio(tp!, tp! + fp!),
			r = ratio(tp!, tp! + fn!),
			f = ratio(2 * tp!, 2 * tp! + fp! + fn!),
			m = mcc(tp!, fp!, fn!, tn!);
		precision[c] = p;
		recall[c] = r;
		f1[c] = f;
		tnr[c] = ratio(tn!, tn! + fp!);
		fpr[c] = ratio(fp!, tn! + fp!);
		fnr[c] = ratio(fn!, tp! + fn!);
		correlations[c] = m;
		pSum += p;
		rSum += r;
		fSum += f;
		mSum += m;
		labelCorrect += tp! + tn!;
	}
	let probabilities: Float64Array | undefined;
	if (input.probabilities) {
		if (input.probabilities.length !== n * k || (!multi && !input.probabilitySource))
			throw new Error('Invalid probabilities or source.');
		probabilities = input.probabilities.slice();
		for (let row = 0; row < n; row++) {
			let sum = 0;
			for (let c = 0; c < k; c++) {
				const v = probabilities[row * k + c]!;
				if (!Number.isFinite(v) || v < 0 || (multi && v > 1))
					throw new Error('Invalid probability.');
				sum += v;
			}
			if (!Number.isFinite(sum)) throw new Error('Probability row sum must be finite.');
			if (!multi)
				for (let c = 0; c < k; c++)
					probabilities[row * k + c] = sum ? probabilities[row * k + c]! / sum : 1 / k;
		}
	} else if (!multi && input.probabilitySource)
		throw new Error('Probability source requires probabilities.');
	const positive = !multi ? (input.positiveLabel ?? classes[k === 1 ? 0 : 1]!) : undefined;
	if (
		!multi &&
		((k <= 2 && !classes.includes(positive!)) ||
			(k > 2 && (input.positiveLabel !== undefined || input.binaryDecisionScores)))
	)
		throw new Error('Invalid binary scoring options.');
	if (
		!multi &&
		input.binaryDecisionScores &&
		(input.binaryDecisionScores.length !== n ||
			input.binaryDecisionScores.some((v) => !Number.isFinite(v)))
	)
		throw new Error('Invalid decision scores.');
	let loss = 0,
		brier = 0;
	if (probabilities && !unseen.length)
		for (let row = 0; row < n; row++)
			for (let c = 0; c < k; c++) {
				const truth = multi
					? input.yTrue[row * k + c]!
					: Number(input.yTrue[row] === classes[c]);
				const p = probabilities[row * k + c]!,
					clipped = Math.max(1e-15, Math.min(1 - 1e-15, p));
				if (multi) loss -= truth * Math.log(clipped) + (1 - truth) * Math.log(1 - clipped);
				else if (truth) loss -= Math.log(clipped);
				if (multi || k !== 2 || c === classes.indexOf(positive!)) brier += (p - truth) ** 2;
			}
	const reason: MetricUnavailableReason = unseen.length
		? 'unseen-validation-labels'
		: 'probabilities-unavailable';
	const logLoss =
		probabilities && !unseen.length
			? available(loss / (multi ? n * k : n))
			: unavailable<number>(reason);
	const brierScore =
		probabilities && !unseen.length
			? available(brier / (multi ? n * k : n))
			: unavailable<number>(reason);
	const source = probabilities
		? { probabilitySource: multi ? ('native' as const) : input.probabilitySource! }
		: {};
	const decisions = !multi ? input.binaryDecisionScores : undefined;
	const rankingSource = decisions
		? { rankingScoreSource: 'decision-function' as const }
		: probabilities
			? { rankingScoreSource: 'probability' as const }
			: {};
	const ranks = (
		kind: 'rocAuc' | 'averagePrecision'
	): [MetricValue<number>, MetricValue<Float32Array>] => {
		if (!input.completeMetrics && !requiredMetrics.includes(kind))
			return [unavailable('not-requested'), unavailable('not-requested')];
		if (unseen.length || (!probabilities && !decisions))
			return [unavailable(reason), unavailable(reason)];
		const count = multi || k > 2 ? k : 1,
			arr = new Float32Array(count);
		let sum = 0,
			defined = 0;
		for (let c = 0; c < count; c++) {
			const truth = new Uint8Array(n),
				scores = new Float64Array(n),
				col = !multi && count === 1 ? classes.indexOf(positive!) : c;
			for (let row = 0; row < n; row++) {
				truth[row] = multi
					? input.yTrue[row * k + c]!
					: Number(input.yTrue[row] === classes[col]);
				scores[row] = decisions ? decisions[row]! : probabilities![row * k + col]!;
			}
			const values = rankBinary(truth, scores),
				value = kind === 'rocAuc' ? values.auc : values.ap;
			arr[c] = value ?? NaN;
			if (value !== undefined) {
				sum += value;
				defined++;
			}
		}
		return defined
			? [available(sum / defined), available(arr)]
			: [
					unavailable('undefined-for-validation-classes'),
					unavailable('undefined-for-validation-classes')
				];
	};
	const [rocAuc, rocAucArray] = ranks('rocAuc'),
		[averagePrecision, apArray] = ranks('averagePrecision');
	const common = {
		sampleCount: n,
		accuracy: correct / n,
		logLoss,
		brierScore,
		rocAuc,
		averagePrecision,
		...source,
		...rankingSource
	};
	if (multi)
		return {
			...common,
			probabilitySource: probabilities ? 'native' : undefined,
			rankingScoreSource: probabilities ? 'probability' : undefined,
			task: 'multi-label',
			labels: [...classes],
			labelAccuracy: labelCorrect / (n * k),
			support,
			labelConfusion: counts,
			precision: pSum / k,
			recall: rSum / k,
			f1: fSum / k,
			matthewsCorrelation: mSum / k,
			precisionPerLabel: precision,
			recallPerLabel: recall,
			f1PerLabel: f1,
			matthewsCorrelationPerLabel: correlations,
			truePositiveRate: recall,
			trueNegativeRate: tnr,
			falsePositiveRate: fpr,
			falseNegativeRate: fnr,
			rocAucPerLabel: rocAucArray,
			averagePrecisionPerLabel: apArray
		};
	const base = {
		...common,
		classes: [...classes],
		unseenLabels: unseen,
		labels,
		confusionMatrix: matrix,
		support
	};
	if (k <= 2) {
		const c = labels.indexOf(positive!);
		const [tp, fp, fn, tn] = counts.subarray(c * 4, c * 4 + 4);
		return {
			...base,
			task: 'binary',
			positiveLabel: positive!,
			precision: ratio(tp!, tp! + fp!),
			recall: ratio(tp!, tp! + fn!),
			f1: ratio(2 * tp!, 2 * tp! + fp! + fn!),
			matthewsCorrelation: mcc(tp!, fp!, fn!, tn!),
			truePositiveRate: ratio(tp!, tp! + fn!),
			trueNegativeRate: ratio(tn!, tn! + fp!),
			falsePositiveRate: ratio(fp!, tn! + fp!),
			falseNegativeRate: ratio(fn!, tp! + fn!)
		};
	}
	let product = 0,
		t2 = 0,
		p2 = 0;
	for (let c = 0; c < width; c++) {
		const t = counts[c * 4]! + counts[c * 4 + 2]!,
			p = counts[c * 4]! + counts[c * 4 + 1]!;
		product += t * p;
		t2 += t * t;
		p2 += p * p;
	}
	return {
		...base,
		task: 'multiclass',
		precision: pSum / width,
		recall: rSum / width,
		f1: fSum / width,
		matthewsCorrelation: ratio(correct * n - product, Math.sqrt((n * n - t2) * (n * n - p2))),
		precisionPerClass: precision,
		recallPerClass: recall,
		f1PerClass: f1,
		truePositiveRate: recall,
		trueNegativeRate: tnr,
		falsePositiveRate: fpr,
		falseNegativeRate: fnr,
		rocAucPerClass: rocAucArray,
		averagePrecisionPerClass: apArray
	};
}
