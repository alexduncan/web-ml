import { array, type NDArrayCore } from 'numpy-ts/core';
import type { TrainTestSplitOptions, TrainTestSplitResult } from './types';

/**
 * Deterministic pseudo-random number generator (Linear Congruential Generator / Mulberry32).
 */
function createSeededRNG(seed: number): () => number {
	let s = Math.floor(seed) >>> 0;
	return function () {
		s |= 0;
		s = (s + 0x6d2b79f5) | 0;
		let t = Math.imul(s ^ (s >>> 15), 1 | s);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

/**
 * Split matrices or arrays into random train and test subsets deterministically.
 *
 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
 * @param y - Target vector with shape `[nSamples]` or array of labels.
 * @param options - Split options (`testSize`, `randomState`, `shuffle`).
 * @returns TrainTestSplitResult containing `{ XTrain, XTest, yTrain, yTest }`.
 *
 * @example
 * ```ts
 * const { XTrain, XTest, yTrain, yTest } = trainTestSplit(X, y, { testSize: 0.2, randomState: 42 });
 * ```
 */
export function trainTestSplit<
	TTarget extends NDArrayCore | readonly (string | number | boolean)[]
>(X: NDArrayCore, y: TTarget, options: TrainTestSplitOptions = {}): TrainTestSplitResult<TTarget> {
	const nSamples = X.shape[0]!;
	const nFeatures = X.shape[1]!;
	const testSize = options.testSize ?? 0.25;
	const randomState = options.randomState ?? 42;
	const shuffle = options.shuffle ?? true;

	if (testSize <= 0 || testSize >= 1) {
		throw new Error('testSize must be between 0.0 and 1.0.');
	}

	const nTest = Math.max(1, Math.round(nSamples * testSize));
	const nTrain = nSamples - nTest;

	const indices: number[] = Array.from({ length: nSamples }, (_, i) => i);

	if (shuffle) {
		const rng = createSeededRNG(randomState);
		for (let i = nSamples - 1; i > 0; i--) {
			const j = Math.floor(rng() * (i + 1));
			const temp = indices[i]!;
			indices[i] = indices[j]!;
			indices[j] = temp;
		}
	}

	const trainIndices = indices.slice(0, nTrain);
	const testIndices = indices.slice(nTrain);

	// Build XTrain and XTest
	const xTrainRows: number[][] = [];
	for (const idx of trainIndices) {
		const row: number[] = [];
		for (let j = 0; j < nFeatures; j++) {
			row.push(Number(X.get([idx, j])));
		}
		xTrainRows.push(row);
	}

	const xTestRows: number[][] = [];
	for (const idx of testIndices) {
		const row: number[] = [];
		for (let j = 0; j < nFeatures; j++) {
			row.push(Number(X.get([idx, j])));
		}
		xTestRows.push(row);
	}

	const XTrain = array(xTrainRows);
	const XTest = array(xTestRows);

	// Build yTrain and yTest
	let yTrain: any;
	let yTest: any;

	if (Array.isArray(y)) {
		yTrain = trainIndices.map((idx) => y[idx]!);
		yTest = testIndices.map((idx) => y[idx]!);
	} else {
		const yNd = y as NDArrayCore;
		const yTrainRows: number[] = trainIndices.map((idx) => Number(yNd.get([idx])));
		const yTestRows: number[] = testIndices.map((idx) => Number(yNd.get([idx])));
		yTrain = array(yTrainRows);
		yTest = array(yTestRows);
	}

	return {
		XTrain,
		XTest,
		yTrain,
		yTest
	};
}
