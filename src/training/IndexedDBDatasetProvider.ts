import { TrainingError } from './errors';
import type { DatasetProvider } from './types';
import type { PreprocessingStep } from './preprocessing';

export interface IndexedDBDatasetConfig {
	readonly dbName: string;
	readonly storeName: string;
	readonly features: readonly string[];
	readonly target?: string;
	readonly keyPath?: string;
	readonly preprocessing?: readonly PreprocessingStep[];
}

export class IndexedDBDatasetProvider implements DatasetProvider {
	readonly sampleCount: number;
	readonly featureCount: number;
	readonly targetCount: number;

	private readonly config: IndexedDBDatasetConfig;
	private readonly fills: ReadonlyMap<string, number>;

	private constructor(
		sampleCount: number,
		config: IndexedDBDatasetConfig,
		fills: ReadonlyMap<string, number>
	) {
		this.sampleCount = sampleCount;
		this.featureCount = config.features.length;
		this.targetCount = config.target ? 1 : 0;
		this.config = config;
		this.fills = fills;
	}

	static async create(config: IndexedDBDatasetConfig): Promise<IndexedDBDatasetProvider> {
		const fills = new Map<string, number>();
		const steps: unknown = config.preprocessing;
		if (steps !== undefined && !Array.isArray(steps))
			throw new TrainingError('invalid-request', 'Preprocessing steps must be an array.');
		for (const [index, step] of (steps ?? []).entries()) {
			if (
				step === null ||
				typeof step !== 'object' ||
				Array.isArray(step) ||
				step.type !== 'impute' ||
				step.strategy !== 'constant' ||
				typeof step.column !== 'string' ||
				(!config.features.includes(step.column) && step.column !== config.target) ||
				typeof step.fillValue !== 'number' ||
				!Number.isFinite(step.fillValue) ||
				fills.has(step.column)
			)
				throw new TrainingError('invalid-request', `Invalid preprocessing step ${index}.`);
			fills.set(step.column, step.fillValue);
		}
		return new Promise((resolve, reject) => {
			const request = indexedDB.open(config.dbName);
			request.onerror = () => reject(new Error(`Failed to open database: ${config.dbName}`));
			request.onsuccess = (event) => {
				const db = (event.target as IDBOpenDBRequest).result;
				try {
					const transaction = db.transaction([config.storeName], 'readonly');
					const store = transaction.objectStore(config.storeName);
					const countRequest = store.count();

					countRequest.onsuccess = () => {
						db.close();
						resolve(new IndexedDBDatasetProvider(countRequest.result, config, fills));
					};
					countRequest.onerror = () => {
						db.close();
						reject(new Error(`Failed to count records in store: ${config.storeName}`));
					};
				} catch (e) {
					db.close();
					reject(
						new Error(`Object store not found or access denied: ${config.storeName}`)
					);
				}
			};
		});
	}

	async load(
		features: Float64Array,
		targets?: Float64Array,
		signal?: AbortSignal,
		onProgress?: (fraction: number) => void
	): Promise<void> {
		if (this.sampleCount === 0) return;
		return new Promise((resolve, reject) => {
			const request = indexedDB.open(this.config.dbName);
			request.onerror = () =>
				reject(
					new TrainingError(
						'invalid-request',
						`Failed to open database: ${this.config.dbName}`
					)
				);

			request.onsuccess = (event) => {
				const db = (event.target as IDBOpenDBRequest).result;

				let transaction: IDBTransaction;
				try {
					transaction = db.transaction([this.config.storeName], 'readonly');
				} catch (e) {
					db.close();
					return reject(
						new TrainingError(
							'invalid-request',
							`Object store not found: ${this.config.storeName}`
						)
					);
				}

				const store = transaction.objectStore(this.config.storeName);
				const batchSize = 10000;
				let rowsLoaded = 0;
				let lastKey: IDBValidKey | undefined = undefined;
				const keyPath = this.config.keyPath ?? 'id';

				const fetchNextBatch = () => {
					if (signal?.aborted) {
						db.close();
						return reject(new Error('Aborted'));
					}

					let query: IDBKeyRange | undefined = undefined;
					if (lastKey !== undefined) {
						query = IDBKeyRange.lowerBound(lastKey, true);
					}

					// Since we are doing multiple async transactions over a potential cursor, wait, IDB transactions can close if we yield to the event loop.
					// A single transaction will close if control is returned to the event loop and there are no pending requests.
					// BUT we are dispatching a new request synchronously in the callback!
					// Actually, the transaction is created OUTSIDE `fetchNextBatch`.
					// If we do store.getAll() and wait for onsuccess, the transaction is kept alive for the duration of the request.
					// Once onsuccess fires, we synchronously process the batch, then synchronously call fetchNextBatch() which fires another store.getAll().
					// Because we dispatch the next request synchronously inside the onsuccess handler of the previous request, the transaction will NOT close!

					try {
						const getRequest = store.getAll(query, batchSize);
						getRequest.onsuccess = () => {
							const records = getRequest.result;
							if (records.length === 0) {
								if (rowsLoaded !== this.sampleCount) {
									db.close();
									return reject(
										new TrainingError(
											'invalid-request',
											'The data source yielded fewer rows than sampleCount.'
										)
									);
								}
								db.close();
								return resolve();
							}

							for (let i = 0; i < records.length; i++) {
								const record = records[i];

								// Write features
								for (const [featureIndex, col] of this.config.features.entries()) {
									let val = record[col];

									// Preprocessing imputation
									if (val === undefined || val === null) {
										const fill = this.fills.get(col);
										if (fill !== undefined) {
											val = fill;
										} else {
											db.close();
											return reject(
												new TrainingError(
													'invalid-request',
													`Missing feature value for column: ${col}`
												)
											);
										}
									}

									if (typeof val !== 'number') {
										db.close();
										return reject(
											new TrainingError(
												'invalid-request',
												`Feature value must be a number for column: ${col}`
											)
										);
									}

									features[rowsLoaded * this.featureCount + featureIndex] = val;
								}

								// Write target
								if (this.targetCount > 0 && targets && this.config.target) {
									let val = record[this.config.target];

									if (val === undefined || val === null) {
										const fill = this.fills.get(this.config.target);
										if (fill !== undefined) {
											val = fill;
										} else {
											db.close();
											return reject(
												new TrainingError(
													'invalid-request',
													`Missing target value for column: ${this.config.target}`
												)
											);
										}
									}

									if (typeof val !== 'number') {
										db.close();
										return reject(
											new TrainingError(
												'invalid-request',
												`Target value must be a number for column: ${this.config.target}`
											)
										);
									}

									targets[rowsLoaded] = val;
								}

								rowsLoaded++;
							}

							onProgress?.(rowsLoaded / this.sampleCount);
							lastKey = records[records.length - 1][keyPath];

							// Check if lastKey is missing
							if (lastKey === undefined && rowsLoaded < this.sampleCount) {
								db.close();
								return reject(
									new TrainingError(
										'invalid-request',
										`Record is missing the keyPath property: ${keyPath}. Cannot paginate.`
									)
								);
							}

							fetchNextBatch();
						};
						getRequest.onerror = () => {
							db.close();
							reject(
								new TrainingError(
									'invalid-request',
									'Failed to fetch batch from IndexedDB'
								)
							);
						};
					} catch (e) {
						db.close();
						reject(
							new TrainingError('invalid-request', 'Transaction closed or failed')
						);
					}
				};

				fetchNextBatch();
			};
		});
	}
}
