import { openDB, type DBSchema, type IDBPDatabase } from 'idb';
import { TrainingError } from './errors';
import type { FittedTrainingResult } from './types';

/** Portable state kept private to tuning checkpoints and resume orchestration. */
export interface TuningCheckpoint {
	readonly result: FittedTrainingResult;
	readonly optimizerState?: Readonly<Record<string, unknown>>;
}

interface TuningCacheSchema extends DBSchema {
	checkpoints: {
		key: string;
		value: {
			readonly key: string;
			readonly runId: number;
			readonly trialId: number;
			readonly rung: number;
			readonly foldIndex: number;
			readonly createdAt: number;
			readonly result: FittedTrainingResult;
			readonly optimizerState?: Readonly<Record<string, unknown>>;
		};
	};
}

const DATABASE_NAME = 'web-ml-tuning-cache';
const DATABASE_VERSION = 1;
const STALE_AFTER_MS = 24 * 60 * 60 * 1000;

/** IndexedDB-backed ephemeral storage for portable tuning trial state. */
export class WeightCache {
	private database?: Promise<IDBPDatabase<TuningCacheSchema>>;
	private closed = false;

	/**
	 * Store one portable trial checkpoint outside worker memory.
	 *
	 * @param runId - Tuning run that owns the checkpoint.
	 * @param trialId - Trial identifier within the run.
	 * @param rung - Hyperband rung or zero for Random Search's current best.
	 * @param result - Portable fitted model result containing copied state.
	 * @param foldIndex - Inner fold associated with a resumable checkpoint; defaults to zero.
	 * @returns A promise resolved after IndexedDB commits the checkpoint.
	 * @throws {TrainingError} If IndexedDB is unavailable or the write fails.
	 * @example
	 * ```ts
	 * await cache.put(1, 3, 0, portableResult, 2);
	 * ```
	 */
	async put(
		runId: number,
		trialId: number,
		rung: number,
		result: FittedTrainingResult,
		foldIndex = 0,
		optimizerState?: Readonly<Record<string, unknown>>
	): Promise<void> {
		try {
			const database = await this.open();
			await database.put('checkpoints', {
				key: checkpointKey(runId, trialId, rung, foldIndex),
				runId,
				trialId,
				rung,
				foldIndex,
				createdAt: Date.now(),
				result,
				optimizerState
			});
		} catch (error) {
			throw storageError(error, 'Unable to persist a tuning checkpoint in IndexedDB.');
		}
	}

	/**
	 * Read one checkpoint for a promoted trial.
	 *
	 * @param runId - Tuning run that owns the checkpoint.
	 * @param trialId - Trial identifier within the run.
	 * @param rung - Rung whose state should resume.
	 * @param foldIndex - Inner fold whose state should resume; defaults to zero.
	 * @returns The portable fitted result, or undefined when no state exists.
	 * @throws {TrainingError} If IndexedDB cannot read the checkpoint.
	 * @example
	 * ```ts
	 * const result = await cache.get(1, 3, 0, 2);
	 * ```
	 */
	async get(
		runId: number,
		trialId: number,
		rung: number,
		foldIndex = 0
	): Promise<TuningCheckpoint | undefined> {
		try {
			const entry = await (
				await this.open()
			).get('checkpoints', checkpointKey(runId, trialId, rung, foldIndex));
			return entry
				? { result: entry.result, optimizerState: entry.optimizerState }
				: undefined;
		} catch (error) {
			throw storageError(error, 'Unable to restore a tuning checkpoint from IndexedDB.');
		}
	}

	/**
	 * Delete one eliminated or superseded trial checkpoint.
	 *
	 * @param runId - Tuning run that owns the checkpoint.
	 * @param trialId - Trial identifier within the run.
	 * @param rung - Rung whose state should be deleted.
	 * @param foldIndex - Inner fold whose state should be deleted; defaults to zero.
	 * @returns A promise resolved after deletion.
	 * @throws {TrainingError} If IndexedDB cannot delete the checkpoint.
	 * @example
	 * ```ts
	 * await cache.delete(1, 3, 0, 2);
	 * ```
	 */
	async delete(runId: number, trialId: number, rung: number, foldIndex = 0): Promise<void> {
		try {
			await (
				await this.open()
			).delete('checkpoints', checkpointKey(runId, trialId, rung, foldIndex));
		} catch (error) {
			throw storageError(error, 'Unable to delete a tuning checkpoint from IndexedDB.');
		}
	}

	/**
	 * Delete every entry owned by one tuning run and close the database connection.
	 *
	 * @param runId - Tuning run whose temporary state must be removed.
	 * @returns A promise resolved after cleanup.
	 * @throws {TrainingError} If IndexedDB cannot enumerate or delete run entries.
	 * @example
	 * ```ts
	 * await cache.clearRun(1);
	 * ```
	 */
	async clearRun(runId: number): Promise<void> {
		try {
			const database = await this.open();
			const transaction = database.transaction('checkpoints', 'readwrite');
			let cursor = await transaction.store.openCursor();
			while (cursor) {
				if (cursor.value.runId === runId) await cursor.delete();
				cursor = await cursor.continue();
			}
			await transaction.done;
		} catch (error) {
			throw storageError(error, 'Unable to clear tuning checkpoints from IndexedDB.');
		} finally {
			this.close();
		}
	}

	/**
	 * Remove abandoned entries left by a closed browser or interrupted worker.
	 *
	 * @returns A promise resolved after stale entries are removed.
	 * @throws {TrainingError} If IndexedDB cannot enumerate or delete stale entries.
	 * @example
	 * ```ts
	 * await cache.removeStaleEntries();
	 * ```
	 */
	async removeStaleEntries(): Promise<void> {
		try {
			const database = await this.open();
			const transaction = database.transaction('checkpoints', 'readwrite');
			let cursor = await transaction.store.openCursor();
			const cutoff = Date.now() - STALE_AFTER_MS;
			while (cursor) {
				if (cursor.value.createdAt < cutoff) await cursor.delete();
				cursor = await cursor.continue();
			}
			await transaction.done;
		} catch (error) {
			throw storageError(error, 'Unable to remove stale tuning checkpoints from IndexedDB.');
		}
	}

	/**
	 * Close the cache database after all transactions have settled.
	 *
	 * @returns Nothing.
	 * @throws This method does not throw.
	 * @example
	 * ```ts
	 * cache.close();
	 * ```
	 */
	close(): void {
		if (this.closed) return;
		this.closed = true;
		void this.database?.then((database) => database.close()).catch(() => undefined);
		this.database = undefined;
	}

	/** Open or reuse the origin-scoped IndexedDB database.
	 * @returns A promise for the checkpoint store database.
	 * @throws {TrainingError} If IndexedDB is unavailable or the cache was closed.
	 * @example
	 * ```ts
	 * const database = await cache.open();
	 * ```
	 * @internal
	 */
	private open(): Promise<IDBPDatabase<TuningCacheSchema>> {
		if (this.closed)
			throw new TrainingError('storage-unavailable', 'The tuning cache is closed.');
		if (typeof indexedDB === 'undefined')
			throw new TrainingError('storage-unavailable', 'IndexedDB is required for tuning.');
		this.database ??= openDB<TuningCacheSchema>(DATABASE_NAME, DATABASE_VERSION, {
			upgrade(database) {
				if (!database.objectStoreNames.contains('checkpoints'))
					database.createObjectStore('checkpoints', { keyPath: 'key' });
			}
		}).then((database) => {
			// Run-scoped keys keep separate search invocations from colliding in this origin store.
			return database;
		});
		return this.database;
	}
}

/** Format the stable compound key for a checkpoint record.
 * @param runId - Search run identifier.
 * @param trialId - Candidate identifier.
 * @param rung - Resource rung or special champion rung.
 * @returns A unique IndexedDB key.
 * @throws This formatter does not throw.
 * @example
 * ```ts
 * const key = checkpointKey(2, 4, 1);
 * ```
 * @internal
 */
function checkpointKey(runId: number, trialId: number, rung: number, foldIndex: number): string {
	return `${runId}:${trialId}:${rung}:${foldIndex}`;
}

/** Convert an IndexedDB exception into the stable tuning storage error.
 * @param error - Original exception from IndexedDB or structured cloning.
 * @param fallback - Message used when the exception has no message.
 * @returns A `TrainingError` with code `storage-unavailable`.
 * @throws This helper does not throw.
 * @example
 * ```ts
 * const failure = storageError(new Error('quota'), 'Could not store weights.');
 * ```
 * @internal
 */
function storageError(error: unknown, fallback: string): TrainingError {
	return error instanceof TrainingError
		? error
		: new TrainingError(
				'storage-unavailable',
				error instanceof Error ? error.message : fallback
			);
}
