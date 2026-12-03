import 'fake-indexeddb/auto';
import { describe, expect, spyOn, test } from 'bun:test';
import { deleteDB, openDB } from 'idb';
import { createPartitionPlan } from './partition-plan';
import { createPartitionPlanStore } from './partition-plan-store';

const targets = Float64Array.of(0, 0, 0, 0, 1, 1, 1, 1);
const first = createPartitionPlan({
	kind: 'k-fold',
	task: 'classification',
	targets,
	folds: 2,
	datasetKey: 'dataset A'
});
const second = createPartitionPlan({ kind: 'holdout', targets, testRatio: 0.5 });

function databaseName(): string {
	return `web-ml-partition-plan-test-${crypto.randomUUID()}`;
}

describe('partition-plan IndexedDB store', () => {
	test('opens lazily and supports put, get, ordered list and delete', async () => {
		const name = databaseName();
		const open = spyOn(indexedDB, 'open');
		const store = createPartitionPlanStore({ databaseName: name });
		try {
			expect(open).not.toHaveBeenCalled();
			expect(await store.get('absent')).toBeUndefined();
			const later = await store.put('a', second);
			const earlier = await store.put('Z', first);
			expect(open).toHaveBeenCalledTimes(1);
			expect(earlier).toEqual({
				name: 'Z',
				partitionKey: first.partitionKey,
				kind: first.kind,
				sampleCount: first.sampleCount,
				datasetKey: 'dataset A',
				savedAt: expect.any(Number)
			});
			const restored = await store.get('Z');
			expect(restored).toEqual(first);
			expect(restored).not.toBe(first);
			const database = await openDB(name, 1);
			try {
				expect(await database.get('plans', 'Z')).toEqual({
					name: 'Z',
					savedAt: earlier.savedAt,
					plan: {
						format: 'web-ml/partition-plan',
						version: 1,
						kind: 'k-fold',
						sampleCount: 8,
						targets: { width: 1, digest: first.targets.digest },
						provenance: {
							source: 'seeded',
							generator: 'xorshift32-fisher-yates/1',
							task: 'classification',
							stratification: 'class',
							randomState: 0
						},
						datasetKey: 'dataset A',
						partitionKey: first.partitionKey,
						folds: 2,
						assignments: first.assignments
					}
				});
			} finally {
				database.close();
			}
			expect(await store.list()).toEqual([earlier, later]);
			expect(await store.delete('Z')).toBe(true);
			expect(await store.delete('Z')).toBe(false);
			expect(await store.get('Z')).toBeUndefined();
		} finally {
			open.mockRestore();
			store.close();
			await deleteDB(name);
		}
	});

	test('rejects collisions, leaves identical keys unchanged and permits replacement', async () => {
		const name = databaseName();
		const store = createPartitionPlanStore({ databaseName: name });
		try {
			const summary = await store.put('comparison', first);
			await expect(store.put('comparison', second)).rejects.toMatchObject({
				code: 'invalid-request',
				message: 'A partition plan named "comparison" already exists.'
			});
			expect(
				await store.put('comparison', { ...first, datasetKey: 'another label' })
			).toEqual(summary);
			expect(await store.get('comparison')).toEqual(first);
			const replacement = await store.put('comparison', second, { overwrite: true });
			expect(replacement.partitionKey).toBe(second.partitionKey);
			expect(await store.get('comparison')).toEqual(second);
		} finally {
			store.close();
			await deleteDB(name);
		}
	});

	test('serializes competing writes and deletes within one database', async () => {
		const name = databaseName();
		const a = createPartitionPlanStore({ databaseName: name });
		const b = createPartitionPlanStore({ databaseName: name });
		try {
			const writes = await Promise.allSettled([a.put('same', first), b.put('same', second)]);
			expect(writes.map((write) => write.status).sort()).toEqual(['fulfilled', 'rejected']);
			expect(await a.list()).toHaveLength(1);
			const deletes = await Promise.all([a.delete('same'), b.delete('same')]);
			expect(deletes.filter(Boolean)).toHaveLength(1);
		} finally {
			a.close();
			b.close();
			await deleteDB(name);
		}
	});

	test('does not share records across database names and can reopen a saved database', async () => {
		const firstName = databaseName();
		const secondName = databaseName();
		const a = createPartitionPlanStore({ databaseName: firstName });
		const b = createPartitionPlanStore({ databaseName: secondName });
		const reopened = createPartitionPlanStore({ databaseName: firstName });
		try {
			await a.put('same', first);
			a.close();
			expect(await reopened.get('same')).toEqual(first);
			expect(await b.get('same')).toBeUndefined();
			await b.put('same', second);
			expect(await b.get('same')).toEqual(second);
			expect(await reopened.get('same')).toEqual(first);
		} finally {
			a.close();
			b.close();
			reopened.close();
			await Promise.all([deleteDB(firstName), deleteDB(secondName)]);
		}
	});

	test('validates names and plans before opening the database', async () => {
		const name = databaseName();
		const open = spyOn(indexedDB, 'open');
		const store = createPartitionPlanStore({ databaseName: name });
		try {
			await expect(store.put('', first)).rejects.toMatchObject({ code: 'invalid-request' });
			await expect(store.get('x'.repeat(257))).rejects.toMatchObject({
				code: 'invalid-request'
			});
			await expect(store.put('valid', { ...first, partitionKey: '' })).rejects.toMatchObject({
				code: 'invalid-request',
				message: 'Invalid partition plan: partitionKey does not match its contents.'
			});
			expect(open).not.toHaveBeenCalled();
		} finally {
			open.mockRestore();
			store.close();
			await deleteDB(name);
		}
	});

	test('rejects missing IndexedDB with the underlying cause', async () => {
		const store = createPartitionPlanStore({ databaseName: databaseName() });
		const original = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB');
		Object.defineProperty(globalThis, 'indexedDB', { configurable: true, value: undefined });
		try {
			await expect(store.list()).rejects.toMatchObject({
				code: 'storage-unavailable',
				cause: expect.any(Error)
			});
		} finally {
			if (original) Object.defineProperty(globalThis, 'indexedDB', original);
			else Reflect.deleteProperty(globalThis, 'indexedDB');
			store.close();
		}
	});

	test('attaches failures to open and retries on a later call', async () => {
		const name = databaseName();
		const store = createPartitionPlanStore({ databaseName: name });
		const cause = new DOMException('Storage is disabled.', 'SecurityError');
		const open = spyOn(indexedDB, 'open').mockImplementationOnce(() => {
			throw cause;
		});
		try {
			await expect(store.get('named')).rejects.toMatchObject({
				code: 'storage-unavailable',
				message: cause.message,
				cause
			});
			expect(await store.get('named')).toBeUndefined();
		} finally {
			open.mockRestore();
			store.close();
			await deleteDB(name);
		}
	});

	test('reports corrupt stored assignments with the validated reason and cause', async () => {
		const name = databaseName();
		const store = createPartitionPlanStore({ databaseName: name });
		try {
			await store.put('corrupt', first);
			const database = await openDB(name, 1);
			try {
				await database.put('plans', {
					name: 'corrupt',
					savedAt: Date.now(),
					plan: { ...first, partitionKey: 'wmlpk1:0000000000000000' }
				});
			} finally {
				database.close();
			}
			await expect(store.get('corrupt')).rejects.toMatchObject({
				code: 'storage-unavailable',
				message:
					'Stored partition plan "corrupt" is invalid: partitionKey does not match its contents.',
				cause: expect.any(Error)
			});
		} finally {
			store.close();
			await deleteDB(name);
		}
	});

	test('rejects every operation after close', async () => {
		const store = createPartitionPlanStore({ databaseName: databaseName() });
		store.close();
		const closed = {
			code: 'storage-unavailable',
			message: 'The partition plan store is closed.'
		};
		await expect(store.put('x', first)).rejects.toMatchObject(closed);
		await expect(store.get('x')).rejects.toMatchObject(closed);
		await expect(store.list()).rejects.toMatchObject(closed);
		await expect(store.delete('x')).rejects.toMatchObject(closed);
	});
});
