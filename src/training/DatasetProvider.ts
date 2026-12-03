import type { DatasetProvider, TrainingData } from './types';
import { TrainingError } from './errors';

import { diagnosticsTracker } from '../diagnostics/tracker';

export class ArrayDatasetProvider implements DatasetProvider {
	readonly sampleCount: number;
	readonly featureCount: number;
	readonly targetCount: number;
	private readonly sourceFeatures: Float64Array;
	private readonly sourceTargets?: Float64Array;

	constructor(
		sampleCount: number,
		featureCount: number,
		targetCount: number,
		features: Float64Array,
		targets?: Float64Array
	) {
		this.sampleCount = sampleCount;
		this.featureCount = featureCount;
		this.targetCount = targetCount;
		this.sourceFeatures = features;
		this.sourceTargets = targets;

		if (this.sourceFeatures.length !== this.sampleCount * this.featureCount) {
			throw new Error('Feature array length does not match sampleCount * featureCount');
		}
		if (
			this.targetCount > 0 &&
			this.sourceTargets?.length !== this.sampleCount * this.targetCount
		) {
			throw new Error('Target array length does not match sampleCount * targetCount');
		}

		const totalBytes = features.byteLength + (targets?.byteLength || 0);
		diagnosticsTracker.trackBufferAllocation(totalBytes);

		// Attempt to use FinalizationRegistry if available to untrack on GC
		if (typeof FinalizationRegistry !== 'undefined') {
			try {
				const registry = new FinalizationRegistry<number>((bytes) => {
					diagnosticsTracker.trackBufferDeallocation(bytes);
				});
				registry.register(this, totalBytes);
			} catch (e) {
				// Ignore if registry fails
			}
		}
	}

	async load(
		features: Float64Array,
		targets?: Float64Array,
		signal?: AbortSignal,
		onProgress?: (fraction: number) => void
	): Promise<void> {
		if (signal?.aborted) throw new Error('Aborted');

		features.set(this.sourceFeatures);
		if (this.targetCount > 0 && targets && this.sourceTargets) {
			targets.set(this.sourceTargets);
		}
		onProgress?.(1.0);
	}
}

export class BatchDatasetProvider implements DatasetProvider {
	readonly sampleCount: number;
	readonly featureCount: number;
	readonly targetCount: number;
	private readonly data: TrainingData;

	constructor(data: TrainingData) {
		this.sampleCount = data.sampleCount;
		this.featureCount = data.featureCount;
		this.targetCount = data.targetCount;
		this.data = data;
	}

	async load(
		features: Float64Array,
		targets?: Float64Array,
		signal?: AbortSignal,
		onProgress?: (fraction: number) => void
	): Promise<void> {
		let rows = 0;
		for await (const batch of this.data.batches) {
			if (signal?.aborted)
				throw new DOMException('The training run was cancelled.', 'AbortError');

			if (!Number.isInteger(batch.rowCount) || batch.rowCount < 1)
				throw new TrainingError(
					'invalid-request',
					'Every batch rowCount must be a positive integer.'
				);
			if (
				!(batch.features instanceof Float64Array) ||
				batch.features.length !== batch.rowCount * this.featureCount
			)
				throw new TrainingError(
					'invalid-request',
					'A feature batch has an invalid length or type.'
				);
			if (rows + batch.rowCount > this.sampleCount)
				throw new TrainingError(
					'invalid-request',
					'The data source yielded more rows than sampleCount.'
				);

			if (this.targetCount > 0 && targets) {
				if (
					!(batch.targets instanceof Float64Array) ||
					batch.targets.length !== batch.rowCount * this.targetCount
				) {
					throw new TrainingError(
						'invalid-request',
						'A target batch has an invalid length or type.'
					);
				}
			}
			features.set(batch.features, rows * this.featureCount);
			if (this.targetCount > 0 && targets)
				targets.set(batch.targets!, rows * this.targetCount);

			rows += batch.rowCount;
			onProgress?.(rows / this.sampleCount);
		}
		if (rows !== this.sampleCount) {
			throw new TrainingError(
				'invalid-request',
				'The data source yielded fewer rows than sampleCount.'
			);
		}
	}
}

/**
 * Concatenates providers in argument order. Child row `r` of provider `k` is combined row
 * `offset_k + r`, where `offset_k` is the sum of preceding sample counts. All children
 * must have equal feature and target counts; the combined sample count is their sum.
 *
 * Loading calls each non-empty child once, sequentially, with exact destination subarray views.
 * Zero-row children are skipped. Child progress is forwarded weighted by row count; no synthetic
 * completion is emitted. Children observe cancellation through the supplied signal, and written
 * row counts are not checked. Reported row indices refer to combined rows.
 *
 * For holdout tuning, combine training then validation and supply their counts as
 * `trainingSampleCount` and `validationSampleCount`.
 * @param providers Providers in concatenation order.
 * @throws {Error} If the list is empty (`At least one dataset provider is required`) or widths differ (`All providers must have the same featureCount and targetCount`).
 * @example
 * ```ts
 * import { createTrainingClient, ArrayDatasetProvider, CombinedDatasetProvider } from 'web-ml';
 * const trainingData = new ArrayDatasetProvider(8, 1, 1, new Float64Array([-4, -3, -2, -1, 1, 2, 3, 4]), new Float64Array([0, 0, 0, 0, 1, 1, 1, 1]));
 * const validationData = new ArrayDatasetProvider(4, 1, 1, new Float64Array([-2, -1, 1, 2]), new Float64Array([0, 0, 1, 1]));
 * const data = new CombinedDatasetProvider([trainingData, validationData]);
 * const trainingSampleCount = trainingData.sampleCount;
 * const validationSampleCount = validationData.sampleCount;
 * const run = createTrainingClient().train({
 *   algorithm: 'hyperparameter-tuning', targetAlgorithm: 'logistic-regression', data,
 *   trainingSampleCount, validationSampleCount, classLabels: ['negative', 'positive'],
 *   searchSpace: { C: { kind: 'log-uniform', min: 0.1, max: 10 } },
 *   scoring: 'f1', thresholdTuning: { positiveLabel: 'positive' },
 *   strategy: { kind: 'random-search', nTrials: 24, randomState: 7 }
 * });
 * ```
 */
export class CombinedDatasetProvider implements DatasetProvider {
	readonly sampleCount: number;
	readonly featureCount: number;
	readonly targetCount: number;
	private readonly providers: readonly DatasetProvider[];

	/**
	 * Creates a combined provider.
	 * @param providers Providers in concatenation order.
	 * @throws {Error} If the list is empty (`At least one dataset provider is required`) or widths differ (`All providers must have the same featureCount and targetCount`).
	 */
	constructor(providers: readonly DatasetProvider[]) {
		if (providers.length === 0) {
			throw new Error('At least one dataset provider is required');
		}
		const firstProvider = providers[0];
		if (!firstProvider) throw new Error('At least one dataset provider is required');
		this.featureCount = firstProvider.featureCount;
		this.targetCount = firstProvider.targetCount;
		this.sampleCount = providers.reduce((acc, p) => acc + p.sampleCount, 0);

		for (const p of providers) {
			if (p.featureCount !== this.featureCount || p.targetCount !== this.targetCount) {
				throw new Error('All providers must have the same featureCount and targetCount');
			}
		}
		this.providers = providers;
	}

	/**
	 * Loads non-empty children sequentially into exact views at their row boundaries.
	 * @param features Combined destination feature array.
	 * @param targets Combined destination target array, when present.
	 * @param signal Cancellation signal forwarded to each child.
	 * @param onProgress Receives child progress weighted by sample count, without synthetic completion.
	 * @returns A promise that resolves when all children have loaded.
	 * @throws Propagates an error from a child provider.
	 */
	async load(
		features: Float64Array,
		targets?: Float64Array,
		signal?: AbortSignal,
		onProgress?: (fraction: number) => void
	): Promise<void> {
		let rowOffset = 0;
		let cumulativeFraction = 0;

		for (const provider of this.providers) {
			if (provider.sampleCount === 0) continue;

			const featureSubarray = features.subarray(
				rowOffset * this.featureCount,
				(rowOffset + provider.sampleCount) * this.featureCount
			);

			const targetSubarray =
				targets && this.targetCount > 0
					? targets.subarray(
							rowOffset * this.targetCount,
							(rowOffset + provider.sampleCount) * this.targetCount
						)
					: undefined;

			const fractionWeight = provider.sampleCount / this.sampleCount;

			await provider.load(featureSubarray, targetSubarray, signal, (fraction) => {
				onProgress?.(cumulativeFraction + fraction * fractionWeight);
			});

			rowOffset += provider.sampleCount;
			cumulativeFraction += fractionWeight;
		}
	}
}
