import {
	array,
	ArrayStorage,
	argmin,
	equal,
	mean,
	multiply,
	reshape,
	square,
	stack,
	subtract,
	sum,
	take,
	NDArrayCore
} from 'numpy-ts/core';
import type { MatrixLike, NumericTensor, NumericTensorInput } from '../../types';
import { to2DArray } from '../../core/array-inputs';
import { TemporaryScope } from '../../training/numeric-temporaries';

/** Configuration options for k-means clustering. */
export interface KMeansOptions {
	/** Number of clusters to fit. */
	nClusters: number;
	/** Maximum update iterations. Default: `300`. */
	maxIterations?: number;
	/** Stop when centroid movement is at most this fraction of the data scale. Default: `1e-4`. */
	tolerance?: number;
	/** Seed used for deterministic centroid selection. Default: `0`. */
	randomState?: number;
}

/**
 * K-Means clustering.
 *
 * Centers start with seeded k-means++ sampling. Empty centers are reset to the farthest samples,
 * and convergence tolerance is scaled by the input feature variance.
 *
 * $$ \underset{C}{\operatorname{argmin}}\sum_{i=1}^{n}\min_{\mu \in C}\lVert x_i-\mu\rVert^2 $$
 *
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 *
 * const run = createTrainingClient().train({
 *   algorithm: 'k-means', options: { nClusters: 2, randomState: 7 },
 *   data: { sampleCount: 4, featureCount: 2, targetCount: 0, batches: (async function* () {
 *     yield { rowCount: 4, features: new Float64Array([0, 0, 0, 1, 10, 10, 10, 11]) };
 *   })() }
 * });
 * const { model } = await run.result;
 * ```
 */
export class KMeans {
	private readonly nClusters: number;
	private readonly maxIterations: number;
	private readonly tolerance: number;
	private readonly randomState: number;
	clusterCenters_: NumericTensor | null = null;
	labels_: NumericTensor | null = null;
	inertia_ = Number.NaN;
	nIter_ = 0;

	/**
	 * Create a k-means estimator.
	 *
	 * @param options - Cluster count and convergence settings.
	 * @returns A new unfitted estimator.
	 * @throws {Error} If an option is invalid.
	 * @example
	 * ```ts
	 * const model = new KMeans({ nClusters: 3 });
	 * ```
	 */
	constructor(options: KMeansOptions) {
		this.nClusters = options.nClusters;
		this.maxIterations = options.maxIterations ?? 300;
		this.tolerance = options.tolerance ?? 1e-4;
		this.randomState = options.randomState ?? 0;
		if (!Number.isInteger(this.nClusters) || this.nClusters < 1)
			throw new Error('nClusters must be a positive integer.');
		if (!Number.isInteger(this.maxIterations) || this.maxIterations < 1)
			throw new Error('maxIterations must be a positive integer.');
		if (!Number.isFinite(this.tolerance) || this.tolerance < 0)
			throw new Error('tolerance must be a non-negative finite number.');
	}

	/**
	 * Fit cluster centers to a feature matrix.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns The fitted estimator.
	 * @throws {Error} If `X` is empty or has fewer samples than clusters.
	 * @example
	 * ```ts
	 * const { model } = await client.train(request).result;
	 * ```
	 
	 * @internal
*/
	fitInternal(X: NDArrayCore): this {
		validateFeatures(X);
		const nSamples = X.shape[0]!;
		if (this.nClusters > nSamples)
			throw new Error('nClusters cannot exceed the number of samples.');
		const initialization = initializeKMeansPlusPlus(X, this.nClusters, this.randomState);
		let centers = initialization.centers as NDArrayCore;

		for (let iteration = 0; iteration < this.maxIterations; iteration += 1) {
			const labels = nearestCenters(X, centers);
			const assignedCenters = take(centers, labels, 0) as NDArrayCore;
			const distances = sum(
				square(subtract(X, assignedCenters) as NDArrayCore) as NDArrayCore,
				1
			) as NDArrayCore;
			const distanceValues = distances.tolist() as number[];
			const usedFarthestRows = new Set<number>();
			const rows: NDArrayCore[] = [];
			for (let cluster = 0; cluster < this.nClusters; cluster += 1) {
				const mask = equal(labels, cluster) as NDArrayCore;
				const count = scalar(sum(mask) as NDArrayCore);
				if (count === 0) {
					let farthest = -1;
					for (let row = 0; row < distanceValues.length; row += 1)
						if (
							!usedFarthestRows.has(row) &&
							(farthest < 0 || distanceValues[row]! > distanceValues[farthest]!)
						)
							farthest = row;
					if (farthest < 0) throw new Error('Unable to reinitialize an empty cluster.');
					usedFarthestRows.add(farthest);
					rows.push(take(X, array([farthest], 'int32'), 0) as NDArrayCore);
				} else {
					const weighted = multiply(
						X,
						reshape(mask, [nSamples, 1]) as NDArrayCore
					) as NDArrayCore;
					rows.push(
						reshape(
							multiply(sum(weighted, 0) as NDArrayCore, 1 / count) as NDArrayCore,
							[1, X.shape[1]!]
						) as NDArrayCore
					);
				}
			}
			const updated = reshape(stack(rows, 0) as NDArrayCore, [
				this.nClusters,
				X.shape[1]!
			]) as NDArrayCore;
			const movement = Math.sqrt(
				scalar(
					sum(
						square(subtract(updated, centers) as NDArrayCore) as NDArrayCore
					) as NDArrayCore
				)
			);
			centers = updated;
			this.nIter_ = iteration + 1;
			if (movement <= this.tolerance * initialization.toleranceScale) break;
		}

		this.clusterCenters_ = centers;
		this.labels_ = nearestCenters(X, centers);
		this.inertia_ = calculateInertia(X, centers, this.labels_ as NDArrayCore);
		return this;
	}

	/**
	 * Assign samples to the nearest fitted center.
	 *
	 * @param X - Feature matrix with the fitted number of columns.
	 * @returns Integer cluster assignments.
	 * @throws {Error} If the estimator is unfitted or dimensions do not match.
	 * @example
	 * ```ts
	 * const labels = model.predict(array([[0], [10]]));
	 * ```
	 */
	predict(X: MatrixLike): NumericTensor {
		if (!this.clusterCenters_)
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		const features = to2DArray(X);
		const centers = this.clusterCenters_ as NDArrayCore;
		validateFeatures(features);
		if (features.shape[1] !== centers.shape[1])
			throw new Error('X must contain the fitted number of features.');
		return nearestCenters(features, centers);
	}
}

/**
 * Initialize centers with deterministic k-means++ sampling and return a data-scaled tolerance.
 *
 * @param X - A feature tensor with samples in rows.
 * @param clusters - Number of initial centers to select.
 * @param seed - Seed for deterministic center selection.
 * @returns Initial centers and the feature-scaled convergence tolerance.
 * @throws {Error} If there are too few samples to select distinct centers.
 * @example
 * ```ts
 * const { centers } = initializeKMeansPlusPlus(array([[0], [4], [9]]), 2, 7);
 * console.log(centers.shape);
 * ```
 */
export function initializeKMeansPlusPlus(
	X: NumericTensorInput,
	clusters: number,
	seed: number
): { centers: NumericTensor; toleranceScale: number } {
	const features = X as NDArrayCore;
	const rows = features.shape[0]!;
	const columns = features.shape[1]!;
	const random = seededRandom(seed);
	const selected: number[] = [Math.floor(random() * rows)];
	const selectedRows = new Set<number>(selected);
	let closestDistances = new Float64Array(rows).fill(Number.POSITIVE_INFINITY);

	while (selected.length < clusters) {
		const scope = new TemporaryScope();
		let values: number[];
		try {
			const differences = new Float64Array(rows * columns);
			const center = selected[selected.length - 1]!;
			for (let row = 0; row < rows; row++)
				for (let column = 0; column < columns; column++)
					differences[row * columns + column] =
						Number(features.get([row, column])) -
						Number(features.get([center, column]));
			const diff = NDArrayCore.fromStorage(
				new ArrayStorage(differences, [rows, columns], [columns, 1], 0, 'float64')
			);
			const squared = scope.track(square(diff) as NDArrayCore);
			values = scope.track(sum(squared, 1) as NDArrayCore).tolist() as number[];
		} finally {
			scope.dispose();
		}
		for (let row = 0; row < rows; row += 1)
			closestDistances[row] = Math.min(closestDistances[row]!, values[row]!);
		let totalDistance = 0;
		for (const value of closestDistances) totalDistance += value;
		let next = -1;
		if (totalDistance > 0 && Number.isFinite(totalDistance)) {
			const threshold = random() * totalDistance;
			let cumulative = 0;
			for (let row = 0; row < rows; row += 1) {
				cumulative += closestDistances[row]!;
				if (
					!selectedRows.has(row) &&
					closestDistances[row]! > 0 &&
					cumulative > threshold
				) {
					next = row;
					break;
				}
			}
		}
		if (next < 0)
			for (let row = 0; row < rows; row += 1)
				if (!selectedRows.has(row)) {
					next = row;
					break;
				}
		if (next < 0) throw new Error('Unable to choose a distinct k-means++ seed.');
		selected.push(next);
		selectedRows.add(next);
	}
	const scope = new TemporaryScope();
	let centers: NDArrayCore | undefined;
	try {
		centers = take(features, scope.track(array(selected, 'int32')), 0) as NDArrayCore;
		const featureMean = scope.track(mean(features, 0) as NDArrayCore);
		const centered = new Float64Array(rows * columns);
		for (let row = 0; row < rows; row++)
			for (let column = 0; column < columns; column++)
				centered[row * columns + column] =
					Number(features.get([row, column])) - Number(featureMean.iget(column));
		const centeredMatrix = NDArrayCore.fromStorage(
			new ArrayStorage(centered, [rows, columns], [columns, 1], 0, 'float64')
		);
		const featureVariance = scope.track(
			mean(scope.track(square(centeredMatrix) as NDArrayCore), 0) as NDArrayCore
		);
		const averageVariance = scalar(scope.track(mean(featureVariance) as NDArrayCore));
		return { centers, toleranceScale: Math.sqrt(Math.max(0, averageVariance) * clusters) };
	} catch (error) {
		centers?.dispose();
		throw error;
	} finally {
		scope.dispose();
	}
}

function validateFeatures(X: NDArrayCore): void {
	if (X.ndim !== 2 || X.shape[0] === 0 || X.shape[1] === 0)
		throw new Error('X must be a non-empty 2D array.');
}

function seededRandom(seed: number): () => number {
	let state = Math.trunc(seed) >>> 0;
	return () => {
		state = (1664525 * state + 1013904223) >>> 0;
		return state / 2 ** 32;
	};
}

function nearestCenters(X: NDArrayCore, centers: NDArrayCore): NDArrayCore {
	const x3 = reshape(X, [X.shape[0]!, 1, X.shape[1]!]) as NDArrayCore;
	const c3 = reshape(centers, [1, centers.shape[0]!, centers.shape[1]!]) as NDArrayCore;
	return argmin(
		sum(square(subtract(x3, c3) as NDArrayCore) as NDArrayCore, 2) as NDArrayCore,
		1
	) as NDArrayCore;
}

function calculateInertia(X: NDArrayCore, centers: NDArrayCore, labels: NDArrayCore): number {
	const assigned = take(centers, labels, 0) as NDArrayCore;
	return scalar(sum(square(subtract(X, assigned) as NDArrayCore) as NDArrayCore) as NDArrayCore);
}

function scalar(value: NDArrayCore | number | bigint): number {
	return typeof value === 'number' || typeof value === 'bigint'
		? Number(value)
		: Number(value.item());
}
