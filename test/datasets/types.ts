import type { NDArrayCore } from 'numpy-ts/core';
import type { ClassificationLabel } from '../../src/types';

/**
 * Generic dataset representation containing data matrix, target vector, and metadata.
 */
export interface Dataset<TTarget = NDArrayCore> {
	/** Feature matrix with shape `[nSamples, nFeatures]`. */
	readonly data: NDArrayCore;
	/** Target values array with shape `[nSamples]`. */
	readonly target: TTarget;
	/** Human-readable names of the feature columns. */
	readonly featureNames: readonly string[];
	/** Names of target categories (if applicable). */
	readonly targetNames?: readonly string[];
}

/**
 * Dataset for classification problems, including categorical label strings.
 */
export interface ClassificationDataset extends Dataset<NDArrayCore> {
	/** Categorical string labels for each sample (e.g. ['setosa', ...]). */
	readonly targetLabels: readonly ClassificationLabel[];
}

/**
 * Options for splitting datasets into train and test sets.
 */
export interface TrainTestSplitOptions {
	/**
	 * Proportion of the dataset to include in the test split (between 0.0 and 1.0).
	 * Default: `0.25`.
	 */
	testSize?: number;

	/**
	 * Seed for deterministic pseudorandom shuffling.
	 * Default: `42`.
	 */
	randomState?: number;

	/**
	 * Whether or not to shuffle the data before splitting.
	 * Default: `true`.
	 */
	shuffle?: boolean;
}

/**
 * Result of trainTestSplit.
 */
export interface TrainTestSplitResult<TTarget = NDArrayCore> {
	readonly XTrain: NDArrayCore;
	readonly XTest: NDArrayCore;
	readonly yTrain: TTarget;
	readonly yTest: TTarget;
}
