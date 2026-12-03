import { neighborIndexLayout } from './neighbor-index';
import {
	getNeighborModelState,
	installNeighborModelState,
	type NeighborHydrationOrigin
} from './neighbor-model-state';
import { queryNeighbors } from './neighbor-search';
import { array, type NDArrayCore } from 'numpy-ts/core';
import type {
	Classifier,
	ClassificationLabel,
	FitOptions,
	MatrixLike,
	NumericTensor,
	VectorLike
} from '../../types';
import type {
	DistanceMetric,
	KNeighborsClassifierOptions,
	NeighborAlgorithm,
	NeighborWeights
} from './types';
import { extractLabels, to2DArray } from '../../core/array-inputs';
import {
	decisionThresholdState,
	restoreDecisionThreshold,
	thresholdedPrediction
} from '../../core/classification-threshold';

/**
 * K-Nearest Neighbors Classifier (KNN).
 *
 * Distances are computed using the Minkowski metric of power $p$:
 * $$ D(x, x') = \left( \sum_{j=1}^d |x_j - x'_j|^p \right)^{1/p} $$
 *
 * Sample weights are assigned based on distance if configured:
 * $$ w_i = \begin{cases} 1 & \text{if weights} = \text{'uniform'} \\ 1 & \text{if } D(x,x_i)=0 \text{ and a zero-distance neighbor exists} \\ 0 & \text{if } D(x,x_i)>0 \text{ and a zero-distance neighbor exists} \\ \frac{1}{D(x,x_i)} & \text{otherwise} \end{cases} $$
 *
 * Predictions are made by majority vote among the $k$ closest neighbors.
 *
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 *
 * const X = [[0, 0], [1, 1], [0, 1], [1, 0]];
 * const y = ['A', 'B', 'A', 'B'];
 * const run = createTrainingClient().train({
 *   algorithm: 'k-neighbors-classifier', options: { nNeighbors: 3, weights: 'distance' },
 *   classLabels: ['A', 'B'],
 *   data: { sampleCount: 4, featureCount: 2, targetCount: 1, batches: (async function* () {
 *     yield { rowCount: 4, features: new Float64Array([0, 0, 1, 1, 0, 1, 1, 0]), targets: new Float64Array([0, 1, 0, 1]) };
 *   })() }
 * });
 * const { model: knn } = await run.result;
 *
 * const preds = knn.predict([[0.2, 0.3]]);
 * console.log('Predicted label:', preds[0]);
 * console.log('Accuracy:', knn.score(X, y));
 * ```
 */
export class KNeighborsClassifier implements Classifier<KNeighborsClassifierOptions> {
	decisionThreshold?: number;
	decisionThresholdPositiveLabel?: ClassificationLabel;
	readonly nNeighbors: number;
	readonly weights: NeighborWeights;
	readonly algorithm: NeighborAlgorithm;
	readonly leafSize: number;
	readonly metric: DistanceMetric;
	readonly p: number;

	private classes: ClassificationLabel[] = [];
	private trainPoints: number[][] = [];
	private trainLabels: ClassificationLabel[] = [];
	private nFeatures = 0;

	/**
	 * Construct a KNeighborsClassifier instance.
	 *
	 * @param options - Nearest neighbor search and distance hyperparameters.
	 * @throws {Error} If `nNeighbors` < 1 or `p` < 1.
	 */
	constructor(options: KNeighborsClassifierOptions = {}) {
		this.nNeighbors = options.nNeighbors ?? 5;
		this.weights = options.weights ?? 'uniform';
		this.algorithm = options.algorithm ?? 'brute';
		this.leafSize = options.leafSize ?? 30;
		if (!['brute', 'kd_tree', 'ball_tree'].includes(this.algorithm))
			throw new Error('Unsupported neighbor algorithm.');
		if (!Number.isSafeInteger(this.leafSize) || this.leafSize < 1)
			throw new Error('leafSize must be a positive safe integer.');
		this.metric = options.metric ?? 'minkowski';
		this.p = options.p ?? 2;

		if (!Number.isInteger(this.nNeighbors) || this.nNeighbors < 1) {
			throw new Error('nNeighbors must be an integer >= 1.');
		}
		if (this.p < 1) {
			throw new Error('p must be >= 1.');
		}
		if (!Number.isFinite(this.p)) throw new Error('p must be finite.');
		if (this.weights !== 'uniform' && this.weights !== 'distance')
			throw new Error('Unsupported neighbor weight mode.');
		if (
			this.metric !== 'minkowski' &&
			this.metric !== 'euclidean' &&
			this.metric !== 'manhattan'
		)
			throw new Error('Unsupported distance metric.');
	}

	/**
	 * Sorted unique class labels.
	 */
	get classes_(): readonly ClassificationLabel[] {
		return [...this.classes];
	}

	/**
	 * Number of features observed in training data.
	 */
	get nFeaturesIn_(): number {
		return this.nFeatures;
	}

	/**
	 * Number of samples in the fitted training set.
	 */
	get nSamplesFit_(): number {
		return this.trainPoints.length;
	}

	/**
	 * Fit the k-nearest neighbors classifier from the training dataset.
	 *
	 * @param X - Training data matrix with shape `[nSamples, nFeatures]`.
	 * @param y - Target values with length `nSamples`.
	 * @param options - Fit options.
	 * @returns The fitted classifier instance for chaining.
	 * @throws {Error} If `X` or `y` are empty or have fewer samples than `nNeighbors`.
	 
	 * @internal
*/
	fitInternal(
		X: MatrixLike,
		y: readonly ClassificationLabel[] | VectorLike,
		options?: FitOptions
	): this {
		const xNd = to2DArray(X);
		const nSamples = xNd.shape[0];
		const nFeatures = xNd.shape[1];
		if (
			nSamples === undefined ||
			nFeatures === undefined ||
			nSamples === 0 ||
			nFeatures === 0
		) {
			throw new Error('X must be a non-empty 2D array.');
		}

		const rawLabels = extractLabels(y);
		if (rawLabels.length !== nSamples) {
			throw new Error('X and y must have the same number of samples.');
		}

		if (nSamples < this.nNeighbors) {
			throw new Error(
				`Expected nNeighbors <= nSamples, but got ${this.nNeighbors} > ${nSamples}.`
			);
		}

		this.nFeatures = nFeatures;
		this.classes = Array.from(new Set(rawLabels)).sort((a, b) => {
			if (typeof a === 'number' && typeof b === 'number') return a - b;
			return String(a).localeCompare(String(b));
		});

		this.trainPoints = [];
		for (let i = 0; i < nSamples; i++) {
			const point: number[] = [];
			for (let j = 0; j < nFeatures; j++) {
				point.push(Number(xNd.get([i, j])));
			}
			this.trainPoints.push(point);
		}
		this.trainLabels = [...rawLabels];

		const compact =
			this.algorithm === 'brute'
				? undefined
				: {
						version: 1,
						algorithm: this.algorithm,
						leafSize: this.leafSize,
						levels: neighborIndexLayout(
							nSamples,
							nFeatures,
							this.leafSize,
							this.algorithm
						).levels,
						permutation: Array.from({ length: nSamples }, (_, row) => row)
					};
		installNeighborModelState(
			this,
			this.trainPoints,
			this.nFeatures,
			this.algorithm,
			this.leafSize,
			compact
		);

		return this;
	}

	/**
	 * Find the K-neighbors of a point.
	 *
	 * @param X - Query point matrix.
	 * @param nNeighbors - Number of neighbors to return (defaults to configured `nNeighbors`).
	 * @returns Object with distance matrix and index matrix.
	 */
	kneighbors(
		X: MatrixLike,
		nNeighbors?: number
	): { distances: NumericTensor; indices: NumericTensor } {
		if (this.trainPoints.length === 0) {
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		}
		const k = nNeighbors ?? this.nNeighbors;
		const xNd = to2DArray(X);
		if (xNd.shape[1] !== this.nFeatures) {
			throw new Error(
				`X has ${xNd.shape[1]} features, but KNeighborsClassifier is expecting ${this.nFeatures} features.`
			);
		}
		const nSamples = xNd.shape[0]!;
		const allDistances: number[][] = [];
		const allIndices: number[][] = [];

		for (let i = 0; i < nSamples; i++) {
			const query = Float64Array.from({ length: this.nFeatures }, (_, col) =>
				Number(xNd.get([i, col]))
			);
			const state = getNeighborModelState(this);
			if (!state) throw new Error('Neighbour model state is unavailable.');
			const topK = queryNeighbors(
				state.points,
				this.trainPoints.length,
				this.nFeatures,
				query,
				k,
				this.metric,
				this.p,
				state.runtime,
				state.certified
			);
			allDistances.push(topK.map((item) => item.distance));
			allIndices.push(topK.map((item) => item.index));
		}

		return {
			distances: array(allDistances),
			indices: array(allIndices)
		};
	}

	/**
	 * Predict the class labels for the provided data.
	 *
	 * @param X - Query samples matrix.
	 * @returns Array of predicted class labels.
	 */
	predict(X: MatrixLike): ClassificationLabel[] {
		if (this.decisionThreshold !== undefined)
			return thresholdedPrediction(this, this.predictProba(X))!;
		const { distances, indices } = this.kneighbors(X);
		const nSamples = distances.shape[0]!;
		const predictions: ClassificationLabel[] = [];

		for (let i = 0; i < nSamples; i++) {
			const { classWeights } = this.accumulateVotes(distances, indices, i);

			let maxWeight = -1;
			let bestClass: ClassificationLabel = this.classes[0]!;
			for (const c of this.classes) {
				const w = classWeights.get(c) ?? 0;
				if (w > maxWeight) {
					maxWeight = w;
					bestClass = c;
				}
			}
			predictions.push(bestClass);
		}

		return predictions;
	}

	/**
	 * Return probability estimates for the test data `X`.
	 *
	 * @param X - Query samples matrix.
	 * @returns 2D array of class probabilities with shape `[nSamples, nClasses]`.
	 */
	predictProba(X: MatrixLike): NumericTensor {
		const { distances, indices } = this.kneighbors(X);
		const nSamples = distances.shape[0]!;
		const probMatrix: number[][] = [];

		for (let i = 0; i < nSamples; i++) {
			const { classWeights, totalWeight } = this.accumulateVotes(distances, indices, i);

			const rowProbs = this.classes.map((c) => {
				const w = classWeights.get(c) ?? 0;
				return totalWeight > 0 ? w / totalWeight : 1 / this.classes.length;
			});
			probMatrix.push(rowProbs);
		}

		return array(probMatrix);
	}

	/**
	 * Return mean accuracy on test samples and labels.
	 *
	 * @param X - Test samples.
	 * @param y - True class labels.
	 * @returns Accuracy fraction between 0.0 and 1.0.
	 */
	score(X: MatrixLike, y: readonly ClassificationLabel[] | VectorLike): number {
		const predictions = this.predict(X);
		const trueLabels = extractLabels(y);

		if (predictions.length !== trueLabels.length || trueLabels.length === 0) {
			throw new Error('X and y must have the same non-zero number of samples.');
		}

		let correct = 0;
		for (let i = 0; i < predictions.length; i++) {
			if (predictions[i] === trueLabels[i]) correct++;
		}
		return correct / trueLabels.length;
	}

	/**
	 * Hyperparameters configured for this estimator.
	 */
	getParams(): Record<string, unknown> {
		return {
			nNeighbors: this.nNeighbors,
			weights: this.weights,
			algorithm: this.algorithm,
			leafSize: this.leafSize,
			metric: this.metric,
			p: this.p
		};
	}

	/**
	 * Export the fitted KNN state to JSON.
	 */
	toJSON(): Record<string, unknown> {
		return {
			params: this.getParams(),
			classes: this.classes.slice(),
			trainPoints: this.trainPoints.map((row) => row.slice()),
			trainLabels: this.trainLabels.slice(),
			nFeatures: this.nFeatures,
			...(getNeighborModelState(this)?.compact
				? {
						index: {
							...getNeighborModelState(this)!.compact!,
							permutation: getNeighborModelState(this)!.compact!.permutation.slice()
						}
					}
				: {}),
			...decisionThresholdState(this)
		};
	}

	/**
	 * Reconstruct a KNeighborsClassifier from JSON.
	 */
	static fromJSON(state: Record<string, unknown>): KNeighborsClassifier {
		const params = (state.params ?? {}) as KNeighborsClassifierOptions;
		const model = new KNeighborsClassifier(params);
		if (Array.isArray(state.classes)) {
			model.classes = [...state.classes] as ClassificationLabel[];
		}
		if (Array.isArray(state.trainPoints)) {
			model.trainPoints = (state.trainPoints as number[][]).map((row) =>
				Array.isArray(row) ? [...row] : row
			);
		}
		if (Array.isArray(state.trainLabels)) {
			model.trainLabels = [...state.trainLabels] as ClassificationLabel[];
		}
		if (
			model.trainLabels.length !== model.trainPoints.length ||
			model.trainLabels.some((label) => !model.classes.includes(label)) ||
			model.classes.some(
				(label) =>
					!(
						typeof label === 'string' ||
						typeof label === 'boolean' ||
						(typeof label === 'number' && Number.isFinite(label))
					)
			)
		)
			throw new Error('Invalid neighbour classifier labels.');
		model.nFeatures = (state.nFeatures as number) ?? 0;
		installNeighborModelState(
			model,
			model.trainPoints,
			model.nFeatures,
			model.algorithm,
			model.leafSize,
			state.index
		);
		restoreDecisionThreshold(model, state);
		return model;
	}

	private accumulateVotes(
		distances: NumericTensor,
		indices: NumericTensor,
		row: number
	): { classWeights: Map<ClassificationLabel, number>; totalWeight: number } {
		const classWeights = new Map<ClassificationLabel, number>();
		let totalWeight = 0;
		let hasExactMatch = false;
		if (this.weights === 'distance') {
			for (let j = 0; j < this.nNeighbors; j += 1)
				if (Number(distances.get([row, j])) === 0) hasExactMatch = true;
		}
		for (let j = 0; j < this.nNeighbors; j++) {
			const neighborIdx = Number(indices.get([row, j]));
			const dist = Number(distances.get([row, j]));
			const label = this.trainLabels[neighborIdx]!;
			let weight = 1.0;
			if (this.weights === 'distance') {
				weight = hasExactMatch ? (dist === 0 ? 1 : 0) : 1.0 / dist;
			}
			classWeights.set(label, (classWeights.get(label) ?? 0) + weight);
			totalWeight += weight;
		}
		return { classWeights, totalWeight };
	}
}

/** Hydrate an internal worker/cache state without trusting payload authority.
 * @param state - Portable model state.
 * @param origin - Provenance selected by the local caller.
 * @returns A fitted model with owned query data.
 * @throws {Error} If model or index structure is invalid.
 * @example
 * ```ts
 * hydrateKNeighborsClassifier(state, 'untrusted-state');
 * ```
 * @internal
 */
export function hydrateKNeighborsClassifier(
	state: Record<string, unknown>,
	origin: NeighborHydrationOrigin
): KNeighborsClassifier {
	const model = KNeighborsClassifier.fromJSON(state);
	const rows = state.trainPoints;
	if (!Array.isArray(rows)) throw new Error('Invalid neighbour training rows.');
	installNeighborModelState(
		model,
		rows,
		model.nFeaturesIn_,
		model.algorithm,
		model.leafSize,
		state.index,
		state.runtimeIndex,
		origin
	);
	return model;
}
