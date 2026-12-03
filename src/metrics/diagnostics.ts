import type { ClassificationLabel } from '../types';
import { evaluateRegressionInternal } from './regression-report';

/** Maximum number of classes supported by the dense diagnostics matrix. */
export const MAX_DIAGNOSTIC_CLASSES = 4_096;

/** Pooled classification counts and macro-averaged metrics. */
export interface ClassificationDiagnostics {
	readonly task: 'classification';
	readonly sampleCount: number;
	/** Class order for every array below. */
	readonly labels: readonly ClassificationLabel[];
	/** Row-major matrix; rows are true classes, columns predicted classes. */
	readonly confusionMatrix: Uint32Array;
	readonly support: Uint32Array;
	readonly predictedCount: Uint32Array;
	readonly accuracy: number;
	readonly precision: number;
	readonly recall: number;
	readonly f1: number;
	readonly precisionPerClass: Float32Array;
	readonly recallPerClass: Float32Array;
	readonly f1PerClass: Float32Array;
}

/** Regression residuals and aggregate metrics. */
export interface RegressionDiagnostics {
	readonly task: 'regression';
	readonly sampleCount: number;
	/** Target minus prediction in source-row order. */
	readonly residuals: Float64Array;
	readonly meanResidual: number;
	readonly meanSquaredError: number;
	readonly rootMeanSquaredError: number;
	readonly meanAbsoluteError: number;
	readonly maxAbsoluteError: number;
	readonly r2: number;
}

/** Diagnostics for either supervised task. */
export type ModelDiagnostics = ClassificationDiagnostics | RegressionDiagnostics;

function labelMap(labels: readonly ClassificationLabel[]): Map<ClassificationLabel, number> {
	if (labels.length > MAX_DIAGNOSTIC_CLASSES)
		throw new RangeError('Too many diagnostic classes.');
	if (labels.length === 0) throw new Error('Labels must not be empty.');
	const indices = new Map<ClassificationLabel, number>();
	for (const [index, label] of labels.entries()) {
		if (
			!(
				typeof label === 'string' ||
				typeof label === 'boolean' ||
				(typeof label === 'number' && Number.isFinite(label))
			) ||
			indices.has(label)
		) {
			throw new Error('Labels must be unique valid class labels.');
		}
		indices.set(label, index);
	}
	return indices;
}

/**
 * Build a row-major confusion matrix and macro classification metrics.
 * Precision is TP / predicted count, recall is TP / support, and F1 is
 * $2PR / (P + R)$; zero denominators produce zero.
 *
 * @param yTrue - Ground-truth labels in source order.
 * @param yPred - Predicted labels in source order.
 * @param labels - Unique class labels defining matrix order.
 * @returns Cloneable classification diagnostics.
 * @throws {Error} If inputs are empty, mismatched, or contain invalid labels.
 * @throws {RangeError} If the number of labels exceeds the supported limit.
 * @example
 * ```ts
 * const result = classificationDiagnostics(['a', 'b'], ['a', 'a'], ['a', 'b']);
 * console.log(result.accuracy); // 0.5
 * ```
 */
export function classificationDiagnostics<T extends ClassificationLabel>(
	yTrue: readonly T[],
	yPred: readonly T[],
	labels: readonly T[]
): ClassificationDiagnostics {
	const lookup = labelMap(labels);
	if (yTrue.length === 0 || yTrue.length !== yPred.length)
		throw new Error('Inputs must have the same non-zero length.');
	const truth = new Uint32Array(yTrue.length);
	const predicted = new Uint32Array(yTrue.length);
	for (let i = 0; i < yTrue.length; i++) {
		const t = lookup.get(yTrue[i]!);
		const p = lookup.get(yPred[i]!);
		if (t === undefined || p === undefined)
			throw new Error('Values must be present in labels.');
		truth[i] = t;
		predicted[i] = p;
	}
	return classificationDiagnosticsFromIndices(truth, predicted, labels);
}

/** Build classification diagnostics from label indices. @internal */
export function classificationDiagnosticsFromIndices(
	trueIndices: Uint32Array,
	predictedIndices: Uint32Array,
	labels: readonly ClassificationLabel[]
): ClassificationDiagnostics {
	labelMap(labels);
	if (trueIndices.length === 0 || trueIndices.length !== predictedIndices.length)
		throw new Error('Inputs must have the same non-zero length.');
	const k = labels.length;
	const confusionMatrix = new Uint32Array(k * k);
	const support = new Uint32Array(k);
	const predictedCount = new Uint32Array(k);
	let correct = 0;
	for (let i = 0; i < trueIndices.length; i++) {
		const t = trueIndices[i]!;
		const p = predictedIndices[i]!;
		if (t >= k || p >= k) throw new Error('Class index outside labels.');
		confusionMatrix[t * k + p]!++;
		support[t]!++;
		predictedCount[p]!++;
		if (t === p) correct++;
	}
	const precisionPerClass = new Float32Array(k);
	const recallPerClass = new Float32Array(k);
	const f1PerClass = new Float32Array(k);
	let precision = 0,
		recall = 0,
		f1 = 0;
	for (let i = 0; i < k; i++) {
		const tp = confusionMatrix[i * k + i]!;
		const p = predictedCount[i] === 0 ? 0 : tp / predictedCount[i]!;
		const r = support[i] === 0 ? 0 : tp / support[i]!;
		const f = p + r === 0 ? 0 : (2 * p * r) / (p + r);
		precisionPerClass[i] = p;
		recallPerClass[i] = r;
		f1PerClass[i] = f;
		precision += p;
		recall += r;
		f1 += f;
	}
	return {
		task: 'classification',
		sampleCount: trueIndices.length,
		labels: [...labels],
		confusionMatrix,
		support,
		predictedCount,
		accuracy: correct / trueIndices.length,
		precision: precision / k,
		recall: recall / k,
		f1: f1 / k,
		precisionPerClass,
		recallPerClass,
		f1PerClass
	};
}

/**
 * Build residual and aggregate regression diagnostics.
 * Residuals are $y - \\hat{y}$ and $R^2 = 1 - \\sum (y-\\hat{y})^2 / \\sum (y-\\bar{y})^2$.
 * A constant target scores 1 for exact predictions and 0 otherwise.
 *
 * @param yTrue - Ground-truth targets in source order.
 * @param yPred - Predicted targets in source order.
 * @returns Cloneable regression diagnostics.
 * @throws {Error} If inputs are empty, mismatched, or non-finite.
 * @example
 * ```ts
 * const result = regressionDiagnostics([1, 2], [1, 3]);
 * console.log(result.meanSquaredError); // 0.5
 * ```
 */
export function regressionDiagnostics(
	yTrue: ArrayLike<number>,
	yPred: ArrayLike<number>
): RegressionDiagnostics {
	const n = yTrue.length;
	if (n === 0 || n !== yPred.length)
		throw new Error('Inputs must have the same non-zero length.');
	const truth = Float64Array.from(yTrue),
		predicted = Float64Array.from(yPred);
	const metrics = evaluateRegressionInternal({
		yTrue: truth,
		yPred: predicted,
		sampleCount: n,
		outputCount: 1
	});
	const residuals = new Float64Array(n);
	let total = 0;
	for (let i = 0; i < n; i++) {
		residuals[i] = truth[i]! - predicted[i]!;
		total += residuals[i]!;
	}
	return {
		task: 'regression',
		sampleCount: n,
		residuals,
		meanResidual: total / n,
		meanSquaredError: metrics.meanSquaredError,
		rootMeanSquaredError: metrics.rootMeanSquaredError,
		meanAbsoluteError: metrics.meanAbsoluteError,
		maxAbsoluteError: metrics.maxError,
		r2: metrics.r2
	};
}
