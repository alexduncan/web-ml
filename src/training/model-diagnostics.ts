import { array, reshape, type NDArrayCore } from 'numpy-ts/core';
import {
	classificationDiagnosticsFromIndices,
	MAX_DIAGNOSTIC_CLASSES,
	regressionDiagnostics
} from '../metrics/diagnostics';
import type { ClassificationDiagnostics, RegressionDiagnostics } from '../metrics/diagnostics';
import type { ClassificationLabel, Classifier, Regressor } from '../types';
import type { DatasetProvider } from './types';
import { createAbortError } from './errors';

/** Cancellation options for held-out diagnostics. */
export interface DiagnoseModelOptions {
	readonly signal?: AbortSignal;
}
/** Class labels in the held-out target encoding order. */
export interface DiagnoseClassifierOptions extends DiagnoseModelOptions {
	readonly classLabels: readonly ClassificationLabel[];
}

/**
 * Evaluate a fitted model on held-out data without changing or disposing it.
 *
 * @param model - Fitted classifier or regressor.
 * @param data - Held-out data with one target per row.
 * @param options - Cancellation signal and, for classifiers, the target encoding labels.
 * @returns Diagnostics for the held-out rows.
 * @throws {Error} If the model, labels, data, or predictions are invalid, or loading is aborted.
 * @throws {RangeError} If the class count exceeds the supported limit.
 * @example
 * ```ts
 * import { ArrayDatasetProvider, createTrainingClient, diagnoseModel } from 'web-ml';
 *
 * const labels = ['no', 'yes'];
 * const trainingData = new ArrayDatasetProvider(
 *   4, 1, 1, new Float64Array([-2, -1, 1, 2]), new Float64Array([0, 0, 1, 1])
 * );
 * const { model: classifier } = await createTrainingClient().train({
 *   algorithm: 'decision-tree-classifier', data: trainingData, classLabels: labels
 * }).result;
 * const heldOutData = new ArrayDatasetProvider(
 *   2, 1, 1, new Float64Array([-1.5, 1.5]), new Float64Array([0, 1])
 * );
 * const diagnostics = await diagnoseModel(classifier, heldOutData, { classLabels: labels });
 * console.log(diagnostics.accuracy);
 * ```
 */
export function diagnoseModel(
	model: Classifier,
	data: DatasetProvider,
	options: DiagnoseClassifierOptions
): Promise<ClassificationDiagnostics>;
export function diagnoseModel(
	model: Regressor,
	data: DatasetProvider,
	options?: DiagnoseModelOptions
): Promise<RegressionDiagnostics>;
export async function diagnoseModel(
	model: Classifier | Regressor,
	data: DatasetProvider,
	options?: DiagnoseModelOptions | DiagnoseClassifierOptions
): Promise<ClassificationDiagnostics | RegressionDiagnostics> {
	if ('multiLabel' in model && (model as { readonly multiLabel?: unknown }).multiLabel === true)
		throw new Error('Multi-label classifiers are not supported by diagnoseModel.');
	const classifier = 'classes_' in model && Array.isArray(model.classes_);
	let labels: readonly ClassificationLabel[] | undefined;
	let lookup: Map<ClassificationLabel, number> | undefined;
	if (classifier) {
		const suppliedLabels =
			options && 'classLabels' in options ? options.classLabels : undefined;
		if (!Array.isArray(suppliedLabels) || suppliedLabels.length < 2)
			throw new Error('At least two classLabels are required.');
		if (suppliedLabels.length > MAX_DIAGNOSTIC_CLASSES)
			throw new RangeError('Too many classLabels.');
		labels = [...suppliedLabels];
		lookup = new Map();
		for (const [index, label] of labels.entries()) {
			if (
				!(
					typeof label === 'string' ||
					typeof label === 'boolean' ||
					(typeof label === 'number' && Number.isFinite(label))
				) ||
				lookup.has(label)
			)
				throw new Error('classLabels must contain unique valid labels.');
			lookup.set(label, index);
		}
		for (const label of (model as Classifier).classes_)
			if (!lookup.has(label)) throw new Error('A model class is absent from classLabels.');
	}
	if (
		!Number.isInteger(data.sampleCount) ||
		data.sampleCount < 1 ||
		data.targetCount !== 1 ||
		!Number.isInteger(data.featureCount) ||
		data.featureCount < 1
	)
		throw new Error('Held-out data requires samples, features, and exactly one target.');
	if (
		'nFeaturesIn_' in model &&
		typeof model.nFeaturesIn_ === 'number' &&
		model.nFeaturesIn_ !== data.featureCount
	)
		throw new Error('Feature count does not match the model.');
	if (options?.signal?.aborted) throw createAbortError();
	const features = new Float64Array(data.sampleCount * data.featureCount);
	const targets = new Float64Array(data.sampleCount);
	await data.load(features, targets, options?.signal);
	if (options?.signal?.aborted) throw createAbortError();
	const source = array(features) as NDArrayCore;
	const matrix = reshape(source, [data.sampleCount, data.featureCount]) as NDArrayCore;
	try {
		if (classifier) {
			const predicted = (model as Classifier).predict(matrix);
			if (predicted.length !== data.sampleCount)
				throw new Error('Prediction count does not match held-out data.');
			const truth = new Uint32Array(data.sampleCount),
				pred = new Uint32Array(data.sampleCount);
			for (let i = 0; i < data.sampleCount; i++) {
				const t = targets[i]!;
				if (!Number.isInteger(t) || t < 0 || t >= labels!.length)
					throw new Error('Target index is outside classLabels.');
				const p = lookup!.get(predicted[i]!);
				if (p === undefined)
					throw new Error('A predicted label is absent from classLabels.');
				truth[i] = t;
				pred[i] = p;
			}
			return classificationDiagnosticsFromIndices(truth, pred, labels!);
		}
		const predicted = (model as Regressor).predict(matrix);
		try {
			if (predicted.size !== data.sampleCount)
				throw new Error('Prediction count does not match held-out data.');
			return regressionDiagnostics(
				targets,
				Float64Array.from({ length: predicted.size }, (_, i) => Number(predicted.iget(i)))
			);
		} finally {
			predicted.dispose();
		}
	} finally {
		source.dispose();
	}
}
