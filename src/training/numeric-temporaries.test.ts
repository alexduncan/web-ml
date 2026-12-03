import { expect, test } from 'bun:test';
import { add, ArrayStorage, NDArrayCore, transpose, wasmFreeBytes, zeros } from 'numpy-ts/core';
import { expectNoWasmLeak, WASM_LEAK_HEADROOM_BYTES } from '../../test/wasm-heap';
import { rowChunks, TemporaryScope } from './numeric-temporaries';

test('scope releases computed arrays and views', () => {
	expectNoWasmLeak(() => {
		const scope = new TemporaryScope();
		try {
			const parent = scope.track(zeros([512, 512]));
			scope.track(parent);
			scope.track(add(parent, parent));
			scope.track(transpose(parent));
			scope.track(
				NDArrayCore.fromStorage(
					new ArrayStorage(new Float64Array(4), [2, 2], [2, 1], 0, 'float64')
				)
			);
		} finally {
			scope.dispose();
			scope.dispose();
		}
	});
}, 30_000);

test('leak checker rejects leaks, failed probes, thenables and insufficient headroom', () => {
	const leaked: NDArrayCore[] = [];
	try {
		expect(() =>
			expectNoWasmLeak(() => {
				leaked.push(zeros([1024]));
			})
		).toThrow();
	} finally {
		for (const value of leaked) value.dispose();
	}
	expect(() =>
		expectNoWasmLeak(() => {}, {
			probe: () =>
				NDArrayCore.fromStorage(
					new ArrayStorage(new Float64Array(262_144), [262_144], [1], 0, 'float64')
				)
		})
	).toThrow();
	expect(() => expectNoWasmLeak(() => Promise.resolve())).toThrow(TypeError);
	const blocks: NDArrayCore[] = [];
	try {
		while (wasmFreeBytes() >= WASM_LEAK_HEADROOM_BYTES) blocks.push(zeros([262_144]));
		expect(() => expectNoWasmLeak(() => {})).toThrow('headroom shortfall');
	} finally {
		for (const block of blocks) block.dispose();
	}
}, 30_000);

test('row chunks cover valid inputs and reject invalid dimensions', () => {
	expect(rowChunks(10, 3, 9)).toEqual([
		{ start: 0, end: 3 },
		{ start: 3, end: 6 },
		{ start: 6, end: 9 },
		{ start: 9, end: 10 }
	]);
	expect(rowChunks(0, 5)).toEqual([]);
	expect(rowChunks(5, 10_000_000)).toEqual(
		Array.from({ length: 5 }, (_, start) => ({ start, end: start + 1 }))
	);
	for (const invalid of [-1, 0.5, Number.MAX_SAFE_INTEGER + 1, NaN, Infinity]) {
		expect(() => rowChunks(invalid, 1)).toThrow(RangeError);
		expect(() => rowChunks(1, invalid)).toThrow(RangeError);
		expect(() => rowChunks(1, 1, invalid)).toThrow(RangeError);
	}
	expect(() => rowChunks(1, 1, 0)).toThrow(RangeError);
});
