import { expect, spyOn } from 'bun:test';
import { type NDArrayCore, wasmFreeBytes, zeros } from 'numpy-ts/core';
import { KERNEL_CHUNK_ELEMENTS } from '../src/training/numeric-temporaries';

/** Minimum free WASM bytes required for a leak check. */
export const WASM_LEAK_HEADROOM_BYTES = 67_108_864;

/** Assert repeated synchronous runs leave free bytes unchanged, with a positive probe. */
export function expectNoWasmLeak(
	run: () => unknown,
	options: { calls?: number; probe?: () => NDArrayCore } = {}
): void {
	const warn = spyOn(console, 'warn');
	const invoke = () => {
		const result = run();
		if (
			result !== null &&
			(typeof result === 'object' || typeof result === 'function') &&
			'then' in result &&
			typeof result.then === 'function'
		)
			throw new TypeError('Leak check must be synchronous');
	};
	const probe = () => {
		const before = wasmFreeBytes();
		const value = (options.probe ?? (() => zeros([KERNEL_CHUNK_ELEMENTS])))();
		try {
			expect(before - wasmFreeBytes()).toBeGreaterThanOrEqual(KERNEL_CHUNK_ELEMENTS * 8);
		} finally {
			value.dispose();
		}
	};
	try {
		const free = wasmFreeBytes();
		if (free < WASM_LEAK_HEADROOM_BYTES)
			throw new Error(
				`WASM leak check headroom shortfall: ${WASM_LEAK_HEADROOM_BYTES - free} bytes`
			);
		invoke();
		probe();
		const baseline = wasmFreeBytes();
		for (let i = 0; i < (options.calls ?? 3); i++) invoke();
		probe();
		expect(wasmFreeBytes()).toBe(baseline);
		expect(
			warn.mock.calls.some(
				(args) =>
					typeof args[0] === 'string' &&
					args[0].startsWith('[numpy-ts] WASM heap exhausted')
			)
		).toBe(false);
	} finally {
		warn.mockRestore();
	}
}
