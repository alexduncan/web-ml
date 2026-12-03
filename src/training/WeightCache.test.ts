import 'fake-indexeddb/auto';
import { describe, expect, it } from 'bun:test';
import { WeightCache } from './WeightCache';
import type { LinearRegressionTrainingResult } from './types';

function portableResult(value: number): LinearRegressionTrainingResult {
	return {
		algorithm: 'linear-regression',
		coefficients: { data: new Float64Array([value]), shape: [1] },
		intercept: value + 1,
		history: [{ iteration: 2, loss: 0.25 }],
		iterations: 2
	};
}

describe('WeightCache', () => {
	it('copies portable typed state into and out of IndexedDB', async () => {
		const cache = new WeightCache();
		const original = portableResult(4);
		const firstMoment = new Float64Array([0.25, 0.5]);
		await cache.put(52001, 3, 1, original, 0, {
			solver: 'adam',
			step: 2,
			firstMoment,
			secondMoment: new Float64Array([0.1, 0.2])
		});
		original.coefficients.data[0] = 99;
		const restored = await cache.get(52001, 3, 1);
		expect(restored?.result.algorithm).toBe('linear-regression');
		expect(restored?.optimizerState?.solver).toBe('adam');
		expect((restored?.optimizerState?.firstMoment as Float64Array)[0]).toBe(0.25);
		if (restored?.result.algorithm === 'linear-regression') {
			expect(restored.result.coefficients.data[0]).toBe(4);
			restored.result.coefficients.data[0] = 22;
		}
		const restoredAgain = await cache.get(52001, 3, 1);
		expect(
			restoredAgain?.result.algorithm === 'linear-regression' &&
				restoredAgain.result.coefficients.data[0]
		).toBe(4);
		await cache.clearRun(52001);
		const verification = new WeightCache();
		expect(await verification.get(52001, 3, 1)).toBeUndefined();
		await verification.clearRun(52001);
	});

	it('keeps checkpoint keys isolated by inner fold', async () => {
		const cache = new WeightCache();
		await cache.put(52005, 4, 2, portableResult(10), 0);
		await cache.put(52005, 4, 2, portableResult(20), 1);
		expect(
			(await cache.get(52005, 4, 2, 0))?.result.algorithm === 'linear-regression'
				? ((await cache.get(52005, 4, 2, 0))!.result as LinearRegressionTrainingResult)
						.intercept
				: undefined
		).toBe(11);
		expect(
			(await cache.get(52005, 4, 2, 1))?.result.algorithm === 'linear-regression'
				? ((await cache.get(52005, 4, 2, 1))!.result as LinearRegressionTrainingResult)
						.intercept
				: undefined
		).toBe(21);
		await cache.delete(52005, 4, 2, 0);
		expect(await cache.get(52005, 4, 2, 0)).toBeUndefined();
		expect(await cache.get(52005, 4, 2, 1)).toBeDefined();
		await cache.clearRun(52005);
	});

	it('removes checkpoints older than the stale-entry window', async () => {
		const cache = new WeightCache();
		await cache.put(52002, 1, 0, portableResult(1));
		const now = Date.now;
		try {
			Date.now = () => now() + 2 * 24 * 60 * 60 * 1000;
			await cache.removeStaleEntries();
		} finally {
			Date.now = now;
		}
		expect(await cache.get(52002, 1, 0)).toBeUndefined();
		await cache.clearRun(52002);
	});

	it('returns a stable storage error when IndexedDB is unavailable', async () => {
		const cache = new WeightCache();
		const original = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB');
		Object.defineProperty(globalThis, 'indexedDB', {
			configurable: true,
			value: undefined
		});
		try {
			await expect(cache.put(52003, 1, 0, portableResult(1))).rejects.toMatchObject({
				code: 'storage-unavailable'
			});
		} finally {
			if (original) Object.defineProperty(globalThis, 'indexedDB', original);
			else Reflect.deleteProperty(globalThis, 'indexedDB');
			cache.close();
		}
	});

	it('maps IndexedDB quota failures to the stable storage error', async () => {
		const cache = new WeightCache();
		const original = Object.getOwnPropertyDescriptor(IDBObjectStore.prototype, 'put');
		Object.defineProperty(IDBObjectStore.prototype, 'put', {
			configurable: true,
			value: () => {
				throw new DOMException('Storage quota exceeded.', 'QuotaExceededError');
			}
		});
		try {
			await expect(cache.put(52004, 1, 0, portableResult(1))).rejects.toMatchObject({
				code: 'storage-unavailable',
				message: 'Storage quota exceeded.'
			});
		} finally {
			if (original) Object.defineProperty(IDBObjectStore.prototype, 'put', original);
			else Reflect.deleteProperty(IDBObjectStore.prototype, 'put');
			cache.close();
		}
	});
});
