import { expect, test } from 'bun:test';
import { ones } from 'numpy-ts/core';
import { expectNoWasmLeak } from '../../../test/wasm-heap';
import { expandPolynomialFeatures } from './polynomial-features';

for (const includeBias of [false, true])
	test(`polynomial view owns its allocation, bias ${includeBias}`, () => {
		const input = ones([500, 4]);
		try {
			expectNoWasmLeak(() => {
				const result = expandPolynomialFeatures(input, { degree: 2, includeBias });
				try {
					const width = includeBias ? 15 : 14;
					expect(result.shape).toEqual([500, width]);
					expect(result.tolist()).toEqual(
						Array.from({ length: 500 }, () => new Array(width).fill(1))
					);
				} finally {
					result.dispose();
				}
			});
		} finally {
			input.dispose();
		}
	}, 30_000);
