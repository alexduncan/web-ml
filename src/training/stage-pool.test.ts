import { describe, expect, test } from 'bun:test';
import { createStagePoolHolder, type StagePoolKey } from './stage-pool';

const A: StagePoolKey = { resource: 1, profile: 'linear', backendIdentity: 'a', shared: true };
const B: StagePoolKey = { ...A, resource: 2 };

function deferred() {
	let resolve!: () => void;
	let reject!: (reason: unknown) => void;
	const promise = new Promise<void>((yes, no) => {
		resolve = yes;
		reject = no;
	});
	return { promise, resolve, reject };
}

describe('stage pool holder', () => {
	test('shares startup and waits to release', async () => {
		const start = deferred();
		const events: string[] = [];
		const pool = { initialize: () => start.promise, terminate: () => events.push('terminate') };
		const holder = createStagePoolHolder(
			() => {
				events.push('create');
				return pool;
			},
			() => events.push('cleanup')
		);
		const calls = Array.from({ length: 4 }, () => holder.acquire(A, 1));
		let settled = false;
		void calls[0]!.then(() => {
			settled = true;
		});
		await Promise.resolve();
		expect(events).toEqual(['create']);
		expect(settled).toBe(false);
		start.resolve();
		expect(await Promise.all(calls)).toEqual([pool, pool, pool, pool]);
		expect(await holder.acquire(A, 9)).toBe(pool);
		await holder.release();
		expect(events).toEqual(['create', 'terminate', 'cleanup']);
	});

	test('orders A, B, A through startup and replacement', async () => {
		const starts = [deferred(), deferred(), deferred()];
		const events: string[] = [];
		let count = 0;
		const holder = createStagePoolHolder((key) => {
			const n = count++;
			events.push(`create ${key.resource}`);
			return {
				initialize: () => starts[n]!.promise,
				terminate: () => events.push(`terminate ${key.resource}`)
			};
		});
		const calls = [A, B, A].map((key) =>
			holder.acquire(key, 1).then(() => events.push(`settle ${key.resource}`))
		);
		await Promise.resolve();
		expect(events).toEqual(['create 1']);
		for (let i = 0; i < 3; i++) {
			starts[i]!.resolve();
			await calls[i];
		}
		expect(events).toEqual([
			'create 1',
			'settle 1',
			'terminate 1',
			'create 2',
			'settle 2',
			'terminate 2',
			'create 1',
			'settle 1'
		]);
		await holder.release();
	});

	test('compares every key field, but not size', async () => {
		let created = 0;
		let terminated = 0;
		const holder = createStagePoolHolder(() => {
			created++;
			return {
				initialize: async () => {},
				terminate: () => {
					terminated++;
				}
			};
		});
		await holder.acquire(A, 1);
		await holder.acquire(A, 2);
		for (const key of [
			B,
			{ ...B, profile: 'logistic' as const },
			{ ...B, profile: 'logistic' as const, backendIdentity: 'b' },
			{ ...B, profile: 'logistic' as const, backendIdentity: 'b', shared: false }
		])
			await holder.acquire(key, 1);
		expect(created).toBe(5);
		expect(terminated).toBe(4);
		await holder.release();
	});

	for (const bFails of [false, true])
		test(`fans out startup failure across intervening ${bFails ? 'failed' : 'successful'} key`, async () => {
			const start = deferred();
			const error = new Error('A failed');
			let created = 0;
			let terminated = 0;
			const holder = createStagePoolHolder((key) => {
				const n = created++;
				return {
					initialize: () =>
						n === 0
							? start.promise
							: key.resource === 2 && bFails
								? Promise.reject(new Error('B failed'))
								: Promise.resolve(),
					terminate: () => {
						terminated++;
					}
				};
			});
			const first = holder.acquire(A, 1).catch((e: unknown) => e);
			const other = holder.acquire(B, 1).catch((e: unknown) => e);
			const waiter = holder.acquire(A, 1).catch((e: unknown) => e);
			await Promise.resolve();
			start.reject(error);
			expect(await first).toBe(error);
			await other;
			expect(await waiter).toBe(error);
			await holder.acquire(A, 1);
			await holder.release();
			expect(created).toBe(3);
			expect(terminated).toBe(3);
		});

	test('propagates undefined rejection and recovers from synchronous throws', async () => {
		const start = deferred();
		let n = 0;
		let terminated = 0;
		const holder = createStagePoolHolder(() => {
			n++;
			if (n === 2) throw new Error('factory');
			return {
				initialize: () => {
					if (n === 3) throw new Error('initialize');
					return n === 1 ? start.promise : Promise.resolve();
				},
				terminate: () => {
					terminated++;
				}
			};
		});
		const first = holder.acquire(A, 1).then(
			() => 'resolved',
			(e: unknown) => e
		);
		const waiter = holder.acquire(A, 1).then(
			() => 'resolved',
			(e: unknown) => e
		);
		await Promise.resolve();
		start.reject(undefined);
		expect(await first).toBeUndefined();
		expect(await waiter).toBeUndefined();
		await expect(holder.acquire(A, 1)).rejects.toThrow('factory');
		await expect(holder.acquire(A, 1)).rejects.toThrow('initialize');
		await holder.acquire(A, 1);
		await holder.release();
		expect(terminated).toBe(3);
	});

	test('release is resource-sensitive and waits for startup', async () => {
		const start = deferred();
		const events: string[] = [];
		const holder = createStagePoolHolder(
			() => ({ initialize: () => start.promise, terminate: () => events.push('terminate') }),
			() => events.push('cleanup')
		);
		await holder.release();
		const acquisition = holder.acquire(A, 1);
		const mismatch = holder.release(2);
		const matching = holder.release(1);
		await Promise.resolve();
		expect(events).toEqual([]);
		start.resolve();
		await acquisition;
		await mismatch;
		await matching;
		expect(events).toEqual(['terminate', 'cleanup']);
		await holder.release();
		expect(events).toEqual(['terminate', 'cleanup']);
	});
});
