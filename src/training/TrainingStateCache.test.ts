import 'fake-indexeddb/auto';
import { describe, expect, it } from 'bun:test';
import { TrainingStateCache } from './TrainingStateCache';
import type { TrainingRequestMetadata } from './orchestrator-protocol';
import type { LinearRegressionTrainingResult } from './types';

const request: TrainingRequestMetadata = {
	algorithm: 'linear-regression',
	options: { solver: 'sgd', maxIterations: 10 },
	data: { sampleCount: 2, featureCount: 1, targetCount: 1 }
};

function result(): LinearRegressionTrainingResult {
	return {
		algorithm: 'linear-regression',
		coefficients: { data: new Float64Array([2]), shape: [1] },
		intercept: 1,
		history: [{ iteration: 1, loss: 0 }],
		iterations: 1
	};
}

describe('TrainingStateCache', () => {
	it('persists incomplete and completed states without retaining training batches', async () => {
		const cache = new TrainingStateCache();
		const key = `state-cache-${crypto.randomUUID()}`;
		await cache.markIncomplete(key);
		expect(await cache.get(key)).toMatchObject({ key, status: 'incomplete' });

		const portable = result();
		await cache.markCompleted(key, request, portable);
		portable.coefficients.data[0] = 99;
		const stored = await cache.get(key);
		expect(stored).toMatchObject({
			key,
			status: 'completed',
			request: { algorithm: 'linear-regression', data: request.data },
			result: { algorithm: 'linear-regression' }
		});
		if (stored?.status === 'completed') {
			expect(stored.result.algorithm).toBe('linear-regression');
			expect(
				stored.result.algorithm === 'linear-regression' &&
					stored.result.coefficients.data[0]
			).toBe(2);
			expect('batches' in stored.request.data).toBe(false);
			expect('features' in stored.request.data).toBe(false);
		}

		await cache.clear(key);
		expect(await cache.get(key)).toBeUndefined();
	});

	it('reports unavailable IndexedDB as a stable storage error', async () => {
		const cache = new TrainingStateCache();
		const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB');
		Object.defineProperty(globalThis, 'indexedDB', { configurable: true, value: undefined });
		try {
			await expect(cache.get('missing')).rejects.toMatchObject({
				code: 'storage-unavailable'
			});
		} finally {
			if (descriptor) Object.defineProperty(globalThis, 'indexedDB', descriptor);
			else Reflect.deleteProperty(globalThis, 'indexedDB');
		}
	});
});
