import { openDB, type DBSchema, type IDBPDatabase } from 'idb';
import { TrainingError } from './errors';
import {
	validatePartitionPlan,
	type PartitionPlan,
	type PartitionPlanKind
} from './partition-plan';

const DATABASE_NAME = 'web-ml-partition-plans';
const DATABASE_VERSION = 1;

/** Options for opening an origin-local partition-plan store. */
export interface PartitionPlanStoreOptions {
	readonly databaseName?: string;
}

/** Metadata for a stored plan. */
export interface PartitionPlanSummary {
	readonly name: string;
	readonly partitionKey: string;
	readonly kind: PartitionPlanKind;
	readonly sampleCount: number;
	readonly datasetKey?: string;
	readonly savedAt: number;
}

/** Origin-local IndexedDB storage for named partition plans. */
export interface PartitionPlanStore {
	/**
	 * Save a named plan or return the existing summary if its partition key matches.
	 * @param name - A name containing 1–256 characters.
	 * @param plan - A valid partition plan to store.
	 * @param options - Set `overwrite` to replace a record with a different key.
	 * @returns Metadata for the stored plan.
	 * @throws {TrainingError} For an invalid request or unavailable storage.
	 * @example
	 * ```ts
	 * await store.put('experiment', plan);
	 * ```
	 */
	put(
		name: string,
		plan: PartitionPlan,
		options?: { readonly overwrite?: boolean }
	): Promise<PartitionPlanSummary>;
	/**
	 * Load and validate a named plan.
	 * @param name - The name used to save the plan.
	 * @returns A validated plan, or undefined when the name is absent.
	 * @throws {TrainingError} For an invalid name, a corrupt record, or unavailable storage.
	 * @example
	 * ```ts
	 * const restored = await store.get('experiment');
	 * ```
	 */
	get(name: string): Promise<PartitionPlan | undefined>;
	/**
	 * Return metadata for all stored plans.
	 * @returns Summaries in ascending code-unit order by name.
	 * @throws {TrainingError} If storage is unavailable or a record is corrupt.
	 * @example
	 * ```ts
	 * const summaries = await store.list();
	 * ```
	 */
	list(): Promise<readonly PartitionPlanSummary[]>;
	/**
	 * Delete a named plan.
	 * @param name - The name to delete.
	 * @returns True if a record was deleted.
	 * @throws {TrainingError} For an invalid name or unavailable storage.
	 * @example
	 * ```ts
	 * const removed = await store.delete('experiment');
	 * ```
	 */
	delete(name: string): Promise<boolean>;
	/**
	 * Close the store and release its connection.
	 * @returns Nothing.
	 * @throws This method does not throw.
	 * @example
	 * ```ts
	 * store.close();
	 * ```
	 */
	close(): void;
}

interface StoredPlan {
	readonly name: string;
	readonly savedAt: number;
	readonly plan: PartitionPlan;
}

interface StoreSchema extends DBSchema {
	plans: { key: string; value: StoredPlan };
}

function storageError(error: unknown, fallback: string): TrainingError {
	if (error instanceof TrainingError) return error;
	return new TrainingError(
		'storage-unavailable',
		error instanceof Error ? error.message : fallback,
		{
			cause: error
		}
	);
}

function checkName(name: string): void {
	if (typeof name !== 'string' || name.length < 1 || name.length > 256)
		throw new TrainingError(
			'invalid-request',
			'A partition plan name must contain between 1 and 256 characters.'
		);
}

function checkedEntry(name: string, stored: StoredPlan): StoredPlan {
	try {
		if (
			!stored ||
			stored.name !== name ||
			!Number.isSafeInteger(stored.savedAt) ||
			stored.savedAt < 0
		)
			throw new Error('record metadata is invalid.');
		return { name, savedAt: stored.savedAt, plan: validatePartitionPlan(stored.plan) };
	} catch (error) {
		const reason =
			error instanceof Error
				? error.message.replace(/^Invalid partition plan: /, '')
				: 'invalid record.';
		throw new TrainingError(
			'storage-unavailable',
			`Stored partition plan "${name}" is invalid: ${reason}`,
			{ cause: error }
		);
	}
}

function summarize(entry: StoredPlan): PartitionPlanSummary {
	const {
		name,
		savedAt,
		plan: { partitionKey, kind, sampleCount, datasetKey }
	} = entry;
	return {
		name,
		partitionKey,
		kind,
		sampleCount,
		...(datasetKey === undefined ? {} : { datasetKey }),
		savedAt
	};
}

/**
 * Create a partition-plan store that opens IndexedDB on first use.
 *
 * @param options - An optional IndexedDB database name.
 * @returns A store for creating, loading, listing and deleting named plans.
 * @throws This function does not open storage. Its async operations report storage failures.
 * @example
 * ```ts
 * import { createPartitionPlan, createPartitionPlanStore } from 'web-ml';
 * const store = createPartitionPlanStore();
 * const plan = createPartitionPlan({
 *   kind: 'holdout', targets: Float64Array.of(0, 0, 1, 1), testRatio: 0.5
 * });
 * await store.put('experiment', plan);
 * store.close();
 * ```
 */
export function createPartitionPlanStore(options?: PartitionPlanStoreOptions): PartitionPlanStore {
	const name = options?.databaseName ?? DATABASE_NAME;
	let pending: Promise<IDBPDatabase<StoreSchema>> | undefined;
	let closed = false;

	function checkOpen(): void {
		if (closed)
			throw new TrainingError('storage-unavailable', 'The partition plan store is closed.');
	}

	async function open(): Promise<IDBPDatabase<StoreSchema>> {
		checkOpen();
		pending ??= Promise.resolve()
			.then(() => {
				if (typeof indexedDB === 'undefined')
					throw new Error('IndexedDB is required for the partition plan store.');
				return openDB<StoreSchema>(name, DATABASE_VERSION, {
					upgrade(database) {
						if (!database.objectStoreNames.contains('plans'))
							database.createObjectStore('plans', { keyPath: 'name' });
					}
				});
			})
			.catch((error: unknown) => {
				pending = undefined;
				throw storageError(error, 'Unable to open the partition plan store.');
			});
		return pending;
	}

	return {
		async put(name, plan, options) {
			checkOpen();
			const snapshot = validatePartitionPlan(plan);
			checkName(name);
			try {
				const database = await open();
				const transaction = database.transaction('plans', 'readwrite');
				const done = transaction.done;
				void done.catch(() => undefined);
				const current = await transaction.store.get(name);
				if (current?.plan?.partitionKey === snapshot.partitionKey) {
					await done;
					return summarize(checkedEntry(name, current));
				}
				if (current && options?.overwrite !== true) {
					await done;
					throw new TrainingError(
						'invalid-request',
						`A partition plan named "${name}" already exists.`
					);
				}
				const entry = { name, savedAt: Date.now(), plan: snapshot };
				await transaction.store.put(entry);
				await done;
				return summarize(entry);
			} catch (error) {
				throw storageError(error, 'Unable to save the partition plan.');
			}
		},
		async get(name) {
			checkOpen();
			checkName(name);
			try {
				const stored = await (await open()).get('plans', name);
				return stored === undefined ? undefined : checkedEntry(name, stored).plan;
			} catch (error) {
				throw storageError(error, 'Unable to load the partition plan.');
			}
		},
		async list() {
			try {
				const database = await open();
				const transaction = database.transaction('plans');
				const done = transaction.done;
				void done.catch(() => undefined);
				const summaries: PartitionPlanSummary[] = [];
				let cursor = await transaction.store.openCursor();
				while (cursor) {
					summaries.push(summarize(checkedEntry(cursor.primaryKey, cursor.value)));
					cursor = await cursor.continue();
				}
				await done;
				return summaries;
			} catch (error) {
				throw storageError(error, 'Unable to list stored partition plans.');
			}
		},
		async delete(name) {
			checkOpen();
			checkName(name);
			try {
				const database = await open();
				const transaction = database.transaction('plans', 'readwrite');
				const done = transaction.done;
				void done.catch(() => undefined);
				const present = (await transaction.store.getKey(name)) !== undefined;
				if (present) await transaction.store.delete(name);
				await done;
				return present;
			} catch (error) {
				throw storageError(error, 'Unable to delete the partition plan.');
			}
		},
		close() {
			if (closed) return;
			closed = true;
			void pending?.then((database) => database.close()).catch(() => undefined);
			pending = undefined;
		}
	};
}
