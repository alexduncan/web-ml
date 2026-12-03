import type { NDArrayCore } from 'numpy-ts/core';
import type { ClassificationLabel } from '../../src/types';
import type { TrainingData } from '../../src/training';

/**
 * Pack a numeric feature matrix and target vector into the worker client's owned-buffer format.
 *
 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
 * @param y - Numeric target vector with shape `[nSamples]`.
 * @returns A one-batch worker training data source.
 * @throws {Error} If the feature and target row counts differ.
 * @example
 * ```ts
 * const data = numericTrainingData(split.XTrain, split.yTrain);
 * ```
 */
export function numericTrainingData(X: NDArrayCore, y: NDArrayCore): TrainingData {
	const sampleCount = X.shape[0] ?? 0;
	const featureCount = X.shape[1] ?? 0;
	if ((y.shape[0] ?? 0) !== sampleCount)
		throw new Error('Feature and target row counts must match.');
	const features = new Float64Array(sampleCount * featureCount);
	for (let row = 0; row < sampleCount; row += 1) {
		for (let column = 0; column < featureCount; column += 1)
			features[row * featureCount + column] = Number(X.get([row, column]));
	}
	const targets = Float64Array.from({ length: sampleCount }, (_, row) => Number(y.get([row])));
	return oneBatch(sampleCount, featureCount, targets, features);
}

/**
 * Pack a feature matrix and categorical labels into the client's indexed-label format.
 *
 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
 * @param labels - Categorical label for each row.
 * @returns Training data and its sorted label table.
 * @throws {Error} If the number of labels differs from the number of rows.
 * @example
 * ```ts
 * const { data, classLabels } = categoricalTrainingData(split.XTrain, split.yTrain);
 * ```
 */
export function categoricalTrainingData(
	X: NDArrayCore,
	labels: readonly ClassificationLabel[]
): { readonly data: TrainingData; readonly classLabels: readonly ClassificationLabel[] } {
	const sampleCount = X.shape[0] ?? 0;
	const featureCount = X.shape[1] ?? 0;
	if (labels.length !== sampleCount) throw new Error('Feature and label row counts must match.');
	const classLabels = [...new Set(labels)].sort(compareLabels);
	const labelIndex = new Map(classLabels.map((label, index) => [label, index]));
	const features = new Float64Array(sampleCount * featureCount);
	for (let row = 0; row < sampleCount; row += 1) {
		for (let column = 0; column < featureCount; column += 1)
			features[row * featureCount + column] = Number(X.get([row, column]));
	}
	const targets = Float64Array.from(labels, (label) => labelIndex.get(label)!);
	return { data: oneBatch(sampleCount, featureCount, targets, features), classLabels };
}

function oneBatch(
	sampleCount: number,
	featureCount: number,
	targets: Float64Array,
	features: Float64Array
): TrainingData {
	return {
		sampleCount,
		featureCount,
		targetCount: 1,
		batches: (async function* () {
			yield { rowCount: sampleCount, features, targets };
		})()
	};
}

function compareLabels(left: ClassificationLabel, right: ClassificationLabel): number {
	if (typeof left === 'number' && typeof right === 'number') return left - right;
	return String(left).localeCompare(String(right));
}
