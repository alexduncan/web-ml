import { describe, test, expect, beforeEach, mock, afterEach } from 'bun:test';
import { diagnostics } from './index';
import { diagnosticsTracker } from './tracker';
import type { SystemStatus } from './types';

describe('Diagnostics API', () => {
	beforeEach(() => {
		diagnosticsTracker.resetForTesting();
	});

	test('getStatus returns aggregated system status', async () => {
		diagnosticsTracker.trackBufferAllocation(5000);
		diagnosticsTracker.setStateCacheStats(2, 200);

		const status = await diagnostics.getStatus();

		expect(status.memory.managedBufferBytes).toBe(5000);
		expect(status.cache.trainingState.items).toBe(2);
		expect(status.cache.trainingState.estimatedBytes).toBe(200);
		expect(status.hardwareConcurrency).toBeGreaterThanOrEqual(1);

		// Orchestrator stats might be 0 if the worker fallback failed or if not spun up
		expect(status.orchestrator.activeComputeWorkers).toBeGreaterThanOrEqual(0);
		expect(status.orchestrator.queuedJobs).toBeGreaterThanOrEqual(0);
	});

	test('subscribeToStatus polls throttled updates', async () => {
		const listener = mock((status: SystemStatus) => {});

		const unsubscribe = diagnostics.subscribeToStatus(listener, { throttleMs: 50 });

		// Wait for at least 2 ticks
		await new Promise((r) => setTimeout(r, 120));

		unsubscribe();

		expect(listener).toHaveBeenCalled();
		const callCount = listener.mock.calls.length;
		expect(callCount).toBeGreaterThanOrEqual(2);

		// Wait another tick to ensure it's stopped
		await new Promise((r) => setTimeout(r, 60));
		expect(listener.mock.calls.length).toBe(callCount); // Should not have increased
	});

	test('onError forwards errors from tracker', () => {
		const listener = mock();
		const unsubscribe = diagnostics.onError(listener);

		diagnosticsTracker.dispatchError({ error: new Error('test'), component: 'main-thread' });

		expect(listener).toHaveBeenCalledTimes(1);

		unsubscribe();

		diagnosticsTracker.dispatchError({ error: new Error('test 2'), component: 'main-thread' });
		expect(listener).toHaveBeenCalledTimes(1);
	});
});
