import { describe, test, expect, beforeEach, mock } from 'bun:test';
import { diagnosticsTracker } from './tracker';
import type { WebMLErrorContext } from './types';

describe('DiagnosticsTracker', () => {
	beforeEach(() => {
		diagnosticsTracker.resetForTesting();
	});

	test('tracks managed buffer bytes accurately', () => {
		expect(diagnosticsTracker.getManagedBytes()).toBe(0);
		diagnosticsTracker.trackBufferAllocation(1024);
		expect(diagnosticsTracker.getManagedBytes()).toBe(1024);
		diagnosticsTracker.trackBufferAllocation(512);
		expect(diagnosticsTracker.getManagedBytes()).toBe(1536);
		diagnosticsTracker.trackBufferDeallocation(1024);
		expect(diagnosticsTracker.getManagedBytes()).toBe(512);
	});

	test('maintains cache statistics and hit rates', () => {
		diagnosticsTracker.setStateCacheStats(5, 5000);
		diagnosticsTracker.trackStateCacheHit(true);
		diagnosticsTracker.trackStateCacheHit(false);

		diagnosticsTracker.setWeightCacheStats(10, 10000);
		diagnosticsTracker.trackWeightCacheHit(true);
		diagnosticsTracker.trackWeightCacheHit(true);

		diagnosticsTracker.setDatasetCacheBytes(20000);

		const stats = diagnosticsTracker.getCacheStats();
		expect(stats.trainingState).toEqual({ items: 5, estimatedBytes: 5000, hits: 1, misses: 1 });
		expect(stats.weights).toEqual({ items: 10, estimatedBytes: 10000, hits: 2, misses: 0 });
		expect(stats.datasets.inMemoryBytes).toBe(20000);
	});

	test('dispatches errors to listeners and handles unsubscription', () => {
		const listenerA = mock((context: WebMLErrorContext) => {});
		const listenerB = mock((context: WebMLErrorContext) => {
			throw new Error('Listener failed');
		});

		const unsubscribeA = diagnosticsTracker.onError(listenerA);
		const unsubscribeB = diagnosticsTracker.onError(listenerB);

		const errorContext: WebMLErrorContext = {
			error: new Error('Test error'),
			component: 'orchestrator'
		};

		// Dispatch error, ensure listener B's failure doesn't prevent A from receiving it (actually A is registered first, so B failing after A is fine. But wait, B throws, does it break others?)
		// To test if B breaking prevents A, let's reverse order
		unsubscribeA();
		unsubscribeB();

		const listenerC = mock((context: WebMLErrorContext) => {
			throw new Error('Listener C failed');
		});
		const listenerD = mock((context: WebMLErrorContext) => {});

		const unsubscribeC = diagnosticsTracker.onError(listenerC);
		const unsubscribeD = diagnosticsTracker.onError(listenerD);

		diagnosticsTracker.dispatchError(errorContext);

		expect(listenerC).toHaveBeenCalledWith(errorContext);
		expect(listenerD).toHaveBeenCalledWith(errorContext);

		unsubscribeC();
		unsubscribeD();

		diagnosticsTracker.dispatchError(errorContext);
		expect(listenerD).toHaveBeenCalledTimes(1); // Should not increase
	});
});
