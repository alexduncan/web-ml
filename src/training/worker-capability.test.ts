import { describe, expect, test } from 'bun:test';
import {
	probeNestedWorker,
	type ProbeWorker,
	type ProbeWorkerConstructor
} from './worker-capability';

class ProbeWorkerDouble extends EventTarget implements ProbeWorker {
	constructor(private readonly behavior: 'ready' | 'error' | 'silent') {
		super();
		queueMicrotask(() => {
			if (behavior === 'ready')
				this.dispatchEvent(new MessageEvent('message', { data: { type: 'ready' } }));
			else if (behavior === 'error') this.dispatchEvent(new Event('error'));
		});
	}

	terminate(): void {}
}

function constructorFor(behavior: 'ready' | 'error' | 'silent'): ProbeWorkerConstructor {
	return class extends ProbeWorkerDouble {
		constructor() {
			super(behavior);
		}
	} as ProbeWorkerConstructor;
}

describe('probeNestedWorker', () => {
	test('recognizes a nested worker that reports ready', async () => {
		expect(
			await probeNestedWorker(
				constructorFor('ready'),
				new URL('https://example.test/probe.js')
			)
		).toBe(true);
	});

	test('selects fallback when worker loading fails or times out', async () => {
		expect(
			await probeNestedWorker(
				constructorFor('error'),
				new URL('https://example.test/probe.js')
			)
		).toBe(false);
		expect(
			await probeNestedWorker(
				constructorFor('silent'),
				new URL('https://example.test/probe.js'),
				1
			)
		).toBe(false);
	});

	test('selects fallback when nested Worker is unavailable or throws during construction', async () => {
		expect(await probeNestedWorker(undefined, new URL('https://example.test/probe.js'))).toBe(
			false
		);
		const BrokenWorker = class {
			constructor() {
				throw new Error('nested workers unavailable');
			}
		} as ProbeWorkerConstructor;
		expect(
			await probeNestedWorker(BrokenWorker, new URL('https://example.test/probe.js'))
		).toBe(false);
	});
});
