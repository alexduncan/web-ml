import { neighborIndexLayout } from './neighbor-index';
import {
	getNeighborModelState,
	installNeighborModelState,
	type NeighborHydrationOrigin
} from './neighbor-model-state';
import { queryNeighbors } from './neighbor-search';
import { array, type NDArrayCore } from 'numpy-ts/core';
import type { FitOptions, MatrixLike, NumericTensor, Regressor, VectorLike } from '../../types';
import type {
	DistanceMetric,
	KNeighborsRegressorOptions,
	NeighborAlgorithm,
	NeighborWeights
} from './types';
import { r2Score } from '../../metrics/regression';
import { to1DArray, to2DArray, toNumbers } from '../../core/array-inputs';

/**
 * K-Nearest Neighbors Regressor (KNN).
 *
 * The target value is predicted by local interpolation of the targets associated
 * of the nearest neighbors in the training set.
 *
 * Mathematical prediction:
 * $$ \hat{y} = \frac{\sum_{i \in N_k(x)} w_i y_i}{\sum_{i \in N_k(x)} w_i} $$
 *
 * where weights $w_i$ are:
 * $$ w_i = \begin{cases} 1 & \text{if weights} = \text{'uniform'} \\ 1 & \text{if } D(x,x_i)=0 \text{ and a zero-distance neighbor exists} \\ 0 & \text{if } D(x,x_i)>0 \text{ and a zero-distance neighbor exists} \\ \frac{1}{D(x,x_i)} & \text{otherwise} \end{cases} $$
 *
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 *
 * const X = [[1], [2], [3], [4], [5]];
 * const y = [1.5, 3.1, 4.8, 6.2, 7.9];
 *
 * const run = createTrainingClient().train({
 *   algorithm: 'k-neighbors-regressor', options: { nNeighbors: 2, weights: 'distance' },
 *   data: { sampleCount: 5, featureCount: 1, targetCount: 1, batches: (async function* () {
 *     yield { rowCount: 5, features: new Float64Array([1, 2, 3, 4, 5]), targets: new Float64Array(y) };
 *   })() }
 * });
 * const { model: reg } = await run.result;
 *
 * const pred = reg.predict([[2.5]]);
 * console.log('Predicted continuous value:', pred.iget(0));
 * console.log('R^2 Score:', reg.score(X, y));
 * ```
 */
export class KNeighborsRegressor implements Regressor<KNeighborsRegressorOptions> {
	readonly nNeighbors: number;
	readonly weights: NeighborWeights;
	readonly algorithm: NeighborAlgorithm;
	readonly leafSize: number;
	readonly metric: DistanceMetric;
	readonly p: number;

	private trainPoints: number[][] = [];
	private trainTargets: number[] = [];
	private nFeatures = 0;

	/**
	 * Construct a KNeighborsRegressor instance.
	 *
	 * @param options - Nearest neighbor regression hyperparameters.
	 * @throws {Error} If `nNeighbors` < 1 or `p` < 1.
	 */
	constructor(options: KNeighborsRegressorOptions = {}) {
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
	 * Fit the k-nearest neighbors regressor from the training dataset.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @param y - Target vector with shape `[nSamples]`.
	 * @param options - Fit options.
	 * @returns The fitted regressor instance for chaining.
	 * @throws {Error} If `X` or `y` are empty or have fewer samples than `nNeighbors`.
	 
	 * @internal
*/
	fitInternal(X: MatrixLike, y: VectorLike, options?: FitOptions): this {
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

		const targets = toNumbers(y);
		if (targets.length !== nSamples) {
			throw new Error('X and y must have the same number of samples.');
		}

		if (nSamples < this.nNeighbors) {
			throw new Error(
				`Expected nNeighbors <= nSamples, but got ${this.nNeighbors} > ${nSamples}.`
			);
		}

		this.nFeatures = nFeatures;
		this.trainPoints = [];
		for (let i = 0; i < nSamples; i++) {
			const point: number[] = [];
			for (let j = 0; j < nFeatures; j++) {
				point.push(Number(xNd.get([i, j])));
			}
			this.trainPoints.push(point);
		}
		this.trainTargets = [...targets];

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
	 * Find the K-neighbors of query points.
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
				`X has ${xNd.shape[1]} features, but KNeighborsRegressor is expecting ${this.nFeatures} features.`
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
	 * Predict continuous values for query samples in `X`.
	 *
	 * @param X - Input feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Vector of continuous predicted targets.
	 */
	predict(X: MatrixLike): NumericTensor {
		const { distances, indices } = this.kneighbors(X);
		const nSamples = distances.shape[0]!;
		const predictions: number[] = [];

		for (let i = 0; i < nSamples; i++) {
			let totalWeight = 0;
			let weightedSum = 0;
			let hasExactMatch = false;
			if (this.weights === 'distance') {
				for (let j = 0; j < this.nNeighbors; j += 1)
					if (Number(distances.get([i, j])) === 0) hasExactMatch = true;
			}

			for (let j = 0; j < this.nNeighbors; j++) {
				const neighborIdx = Number(indices.get([i, j]));
				const dist = Number(distances.get([i, j]));
				const target = this.trainTargets[neighborIdx]!;

				let weight = 1.0;
				if (this.weights === 'distance') {
					weight = hasExactMatch ? (dist === 0 ? 1 : 0) : 1.0 / dist;
				}
				weightedSum += weight * target;
				totalWeight += weight;
			}

			predictions.push(totalWeight > 0 ? weightedSum / totalWeight : 0);
		}

		return array(predictions);
	}

	/**
	 * Compute the coefficient of determination $R^2$ on test data.
	 *
	 * @param X - Test samples with shape `[nSamples, nFeatures]`.
	 * @param y - True targets with shape `[nSamples]`.
	 * @returns The $R^2$ score.
	 */
	score(X: MatrixLike, y: VectorLike): number {
		const yPred = this.predict(X);
		const yTrue = to1DArray(y);
		return r2Score(yTrue, yPred);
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
	 * Export the fitted KNN regressor state to JSON.
	 */
	toJSON(): Record<string, unknown> {
		return {
			params: this.getParams(),
			trainPoints: this.trainPoints.map((row) => row.slice()),
			trainTargets: this.trainTargets.slice(),
			nFeatures: this.nFeatures,
			...(getNeighborModelState(this)?.compact
				? {
						index: {
							...getNeighborModelState(this)!.compact!,
							permutation: getNeighborModelState(this)!.compact!.permutation.slice()
						}
					}
				: {})
		};
	}

	/**
	 * Reconstruct a KNeighborsRegressor from JSON.
	 */
	static fromJSON(state: Record<string, unknown>): KNeighborsRegressor {
		const params = (state.params ?? {}) as KNeighborsRegressorOptions;
		const model = new KNeighborsRegressor(params);
		if (Array.isArray(state.trainPoints)) {
			model.trainPoints = (state.trainPoints as number[][]).map((row) =>
				Array.isArray(row) ? [...row] : row
			);
		}
		if (Array.isArray(state.trainTargets)) {
			model.trainTargets = [...state.trainTargets] as number[];
		}
		if (
			model.trainTargets.length !== model.trainPoints.length ||
			!model.trainTargets.every(Number.isFinite)
		)
			throw new Error('Invalid neighbour regression targets.');
		model.nFeatures = (state.nFeatures as number) ?? 0;
		installNeighborModelState(
			model,
			model.trainPoints,
			model.nFeatures,
			model.algorithm,
			model.leafSize,
			state.index
		);
		return model;
	}
}

/** Hydrate an internal worker/cache state without trusting payload authority.
 * @param state - Portable model state.
 * @param origin - Provenance selected by the local caller.
 * @returns A fitted model with owned query data.
 * @throws {Error} If model or index structure is invalid.
 * @example
 * ```ts
 * hydrateKNeighborsRegressor(state, 'untrusted-state');
 * ```
 * @internal
 */
export function hydrateKNeighborsRegressor(
	state: Record<string, unknown>,
	origin: NeighborHydrationOrigin
): KNeighborsRegressor {
	const model = KNeighborsRegressor.fromJSON(state);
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
