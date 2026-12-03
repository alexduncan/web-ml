import { openDB, type DBSchema, type IDBPDatabase } from 'idb';
import { TrainingError } from './errors';
import type { TrainingRequestMetadata } from './orchestrator-protocol';
import type { TrainingResult } from './types';

interface TrainingStateCacheSchema extends DBSchema {
	states: {
		key: string;
		value: TrainingStateCacheEntry;
	};
}

/** Persistent cache entry for one explicitly keyed training command. */
export type TrainingStateCacheEntry =
	| {
			readonly key: string;
			readonly status: 'incomplete';
			readonly updatedAt: number;
	  }
	| {
			readonly key: string;
			readonly status: 'completed';
			readonly updatedAt: number;
			readonly request: TrainingRequestMetadata;
			readonly result: TrainingResult;
			readonly validationMetrics?:
				| import('../metrics/types').ClassificationMetrics
				| import('../metrics/types').RegressionMetrics;
	  };

const DATABASE_NAME = 'web-ml-training-state-cache';
const DATABASE_VERSION = 1;

/** IndexedDB storage for persistent run markers and portable fitted results. */
export class TrainingStateCache {
	private database?: Promise<IDBPDatabase<TrainingStateCacheSchema>>;

	/**
	 * Mark a keyed run as incomplete before its input is accepted.
	 *
	 * @param key - Caller-provided cache identity.
	 * @returns A promise resolved after the marker is committed.
	 * @throws {TrainingError} If IndexedDB is unavailable or the write fails.
	 * @example
	 * ```ts
	 * await cache.markIncomplete('iris-logistic-v1');
	 * ```
	 */
	async markIncomplete(key: string): Promise<void> {
		try {
			await (
				await this.open()
			).put('states', {
				key: validateKey(key),
				status: 'incomplete',
				updatedAt: Date.now()
			});
		} catch (error) {
			throw storageError(error, 'Unable to persist the incomplete training marker.');
		}
	}

	/**
	 * Store a portable completed result and the metadata needed to hydrate it.
	 *
	 * @param key - Caller-provided cache identity.
	 * @param request - Request options and dimensions; the batch stream is excluded.
	 * @param result - Portable result returned by the training engine.
	 * @returns A promise resolved after the result is committed.
	 * @throws {TrainingError} If IndexedDB is unavailable or the write fails.
	 * @example
	 * ```ts
	 * await cache.markCompleted('iris-logistic-v1', requestMetadata, result);
	 * ```
	 */
	async markCompleted(
		key: string,
		request: TrainingRequestMetadata,
		result: TrainingResult,
		validationMetrics?:
			| import('../metrics/types').ClassificationMetrics
			| import('../metrics/types').RegressionMetrics
	): Promise<void> {
		try {
			await (
				await this.open()
			).put('states', {
				key: validateKey(key),
				status: 'completed',
				updatedAt: Date.now(),
				request,
				result,
				...(validationMetrics ? { validationMetrics } : {})
			});
		} catch (error) {
			throw storageError(error, 'Unable to persist the completed training result.');
		}
	}

	/**
	 * Read one persistent training state.
	 *
	 * @param key - Caller-provided cache identity.
	 * @returns The stored state, or undefined when no state exists.
	 * @throws {TrainingError} If IndexedDB is unavailable or the read fails.
	 * @example
	 * ```ts
	 * const state = await cache.get('iris-logistic-v1');
	 * ```
	 */
	async get(key: string): Promise<TrainingStateCacheEntry | undefined> {
		try {
			return await (await this.open()).get('states', validateKey(key));
		} catch (error) {
			throw storageError(error, 'Unable to read cached training state.');
		}
	}

	/**
	 * Remove one persistent training state.
	 *
	 * @param key - Caller-provided cache identity.
	 * @returns A promise resolved after deletion.
	 * @throws {TrainingError} If IndexedDB is unavailable or deletion fails.
	 * @example
	 * ```ts
	 * await cache.clear('iris-logistic-v1');
	 * ```
	 */
	async clear(key: string): Promise<void> {
		try {
			await (await this.open()).delete('states', validateKey(key));
		} catch (error) {
			throw storageError(error, 'Unable to clear cached training state.');
		}
	}

	/** Open or reuse the origin-scoped training cache database.
	 * @returns A promise for the training state database.
	 * @throws {TrainingError} If IndexedDB is unavailable or database setup fails.
	 * @example
	 * ```ts
	 * const database = await cache.open();
	 * ```
	 * @internal
	 */
	private open(): Promise<IDBPDatabase<TrainingStateCacheSchema>> {
		if (typeof indexedDB === 'undefined')
			throw new TrainingError(
				'storage-unavailable',
				'IndexedDB is required for training state cache.'
			);
		this.database ??= openDB<TrainingStateCacheSchema>(DATABASE_NAME, DATABASE_VERSION, {
			upgrade(database) {
				if (!database.objectStoreNames.contains('states'))
					database.createObjectStore('states', { keyPath: 'key' });
			}
		}).catch((error: unknown) => {
			throw storageError(error, 'Unable to open the training state cache.');
		});
		return this.database;
	}
}

/** Validate an explicit cache identity.
 * @param key - Caller-provided cache identity.
 * @returns The validated cache identity.
 * @throws {TrainingError} If the key is empty or contains only whitespace.
 * @example
 * ```ts
 * const key = validateKey('iris-v1');
 * ```
 * @internal
 */
function validateKey(key: string): string {
	if (typeof key !== 'string' || key.trim().length === 0)
		throw new TrainingError('invalid-request', 'cacheKey must be a non-empty string.');
	return key;
}

/** Convert browser storage failures to the stable training storage error.
 * @param error - Original IndexedDB or structured-clone failure.
 * @param message - Context for the failed cache operation.
 * @returns A typed storage error.
 * @throws This function does not throw.
 * @example
 * ```ts
 * const error = storageError(reason, 'Unable to read cached state.');
 * ```
 * @internal
 */
function storageError(error: unknown, message: string): TrainingError {
	return new TrainingError(
		'storage-unavailable',
		error instanceof Error ? error.message : message
	);
}
