import { describe, it, expect, beforeEach, afterEach, spyOn } from 'bun:test';
import { IndexedDBDatasetProvider } from './IndexedDBDatasetProvider';
import type { PreprocessingStep } from './preprocessing';
import 'fake-indexeddb/auto';
import { TrainingError } from './errors';

describe('IndexedDBDatasetProvider', () => {
	const dbName = 'test_db';
	const storeName = 'test_store';

	beforeEach(async () => {
		// Initialize the database with some records
		return new Promise<void>((resolve, reject) => {
			const req = indexedDB.open(dbName, 1);
			req.onupgradeneeded = () => {
				const db = req.result;
				db.createObjectStore(storeName, { keyPath: 'id' });
			};
			req.onsuccess = () => {
				const db = req.result;
				const tx = db.transaction(storeName, 'readwrite');
				const store = tx.objectStore(storeName);

				// Add 25000 records
				for (let i = 0; i < 25000; i++) {
					store.add({
						id: i,
						age: 20 + (i % 50),
						income: 50000 + i,
						churn: i % 2
					});
				}

				tx.oncomplete = () => {
					db.close();
					resolve();
				};
				tx.onerror = () => reject(tx.error);
			};
			req.onerror = () => reject(req.error);
		});
	});

	afterEach(async () => {
		return new Promise<void>((resolve, reject) => {
			const req = indexedDB.deleteDatabase(dbName);
			req.onsuccess = () => resolve();
			req.onerror = () => reject(req.error);
		});
	});

	it('counts total rows and initializes properties correctly', async () => {
		const provider = await IndexedDBDatasetProvider.create({
			dbName,
			storeName,
			features: ['age', 'income'],
			target: 'churn'
		});

		expect(provider.sampleCount).toBe(25000);
		expect(provider.featureCount).toBe(2);
		expect(provider.targetCount).toBe(1);
	});

	it('fetches data in chunks and populates arrays', async () => {
		const provider = await IndexedDBDatasetProvider.create({
			dbName,
			storeName,
			features: ['age', 'income'],
			target: 'churn'
		});

		const features = new Float64Array(provider.sampleCount * provider.featureCount);
		const targets = new Float64Array(provider.sampleCount * provider.targetCount);

		await provider.load(features, targets);

		// First row
		expect(features[0]).toBe(20);
		expect(features[1]).toBe(50000);
		expect(targets[0]).toBe(0);

		// Last row
		expect(features[24999 * 2]).toBe(20 + (24999 % 50));
		expect(features[24999 * 2 + 1]).toBe(50000 + 24999);
		expect(targets[24999]).toBe(24999 % 2);
	});

	it('throws an error if a required feature is missing', async () => {
		// Insert a bad record
		await new Promise<void>((resolve, reject) => {
			const req = indexedDB.open(dbName);
			req.onsuccess = () => {
				const db = req.result;
				const tx = db.transaction(storeName, 'readwrite');
				tx.objectStore(storeName).add({ id: 99999, age: 30, churn: 1 }); // Missing 'income'
				tx.oncomplete = () => {
					db.close();
					resolve();
				};
			};
		});

		const provider = await IndexedDBDatasetProvider.create({
			dbName,
			storeName,
			features: ['age', 'income'],
			target: 'churn'
		});

		const features = new Float64Array(provider.sampleCount * provider.featureCount);
		const targets = new Float64Array(provider.sampleCount * provider.targetCount);

		await expect(provider.load(features, targets)).rejects.toBeInstanceOf(TrainingError);
	});

	it('uses constant imputer for missing values', async () => {
		// Insert a bad record
		await new Promise<void>((resolve, reject) => {
			const req = indexedDB.open(dbName);
			req.onsuccess = () => {
				const db = req.result;
				const tx = db.transaction(storeName, 'readwrite');
				tx.objectStore(storeName).add({ id: 99999, age: 30, churn: 1 }); // Missing 'income'
				tx.oncomplete = () => {
					db.close();
					resolve();
				};
			};
		});

		const provider = await IndexedDBDatasetProvider.create({
			dbName,
			storeName,
			features: ['age', 'income'],
			target: 'churn',
			preprocessing: [
				{ type: 'impute', column: 'income', strategy: 'constant', fillValue: -1 }
			]
		});

		const features = new Float64Array(provider.sampleCount * provider.featureCount);
		const targets = new Float64Array(provider.sampleCount * provider.targetCount);

		await provider.load(features, targets);

		// The bad record should have been imputed with -1
		expect(features[25000 * 2 + 1]).toBe(-1);
	});

	it('rejects invalid preprocessing before opening storage', async () => {
		const valid = { type: 'impute', column: 'age', strategy: 'constant', fillValue: 0 };
		const cases: unknown[] = [
			{},
			[{ ...valid, strategy: 'mean' }],
			[{ ...valid, strategy: 'median' }],
			[{ type: 'one-hot', column: 'age' }],
			[{ type: 'impute', column: 'age', strategy: 'constant' }],
			[{ ...valid, fillValue: NaN }],
			[{ ...valid, fillValue: Infinity }],
			[{ ...valid, column: 'unknown' }],
			[valid, valid]
		];
		const open = spyOn(indexedDB, 'open');
		try {
			for (const preprocessing of cases) {
				await expect(
					IndexedDBDatasetProvider.create({
						dbName,
						storeName,
						features: ['age'],
						target: 'churn',
						preprocessing: preprocessing as readonly PreprocessingStep[]
					})
				).rejects.toMatchObject({ code: 'invalid-request' });
			}
			expect(open).not.toHaveBeenCalled();
		} finally {
			open.mockRestore();
		}
	});
});
