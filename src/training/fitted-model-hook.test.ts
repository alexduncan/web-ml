import { describe, expect, it } from 'bun:test';
import type { NumericTensor } from '../types';
import type { TabularOutputColumn } from './tabular-preprocessing';
import { TrainingError } from './errors';
import {
	assertFittedModelHook,
	buildHookPreprocessing,
	invokeFittedModelHook,
	type FittedModelContext
} from './fitted-model-hook';
import { fitTabularPreprocessor } from './tabular-preprocessing';

function tensor(): { value: NumericTensor; disposals: () => number } {
	let count = 0;
	const value = {
		dispose: () => {
			count += 1;
		}
	} as unknown as NumericTensor;
	return { value, disposals: () => count };
}

function context(): {
	value: FittedModelContext;
	training: ReturnType<typeof tensor>;
	validation: ReturnType<typeof tensor>;
} {
	const training = tensor(),
		validation = tensor();
	return {
		training,
		validation,
		value: {
			kind: 'fold',
			foldIndex: 0,
			trainingIndices: new Uint32Array([0, 1]),
			validationIndices: new Uint32Array([2]),
			preprocessing: {
				featureNamesOut: ['x'],
				outputColumns: [{ source: 'x', sourceIndex: 0, role: 'value' }],
				trainingFeatures: training.value,
				validationFeatures: validation.value
			}
		}
	};
}

function typeCheckOutputColumns(context: FittedModelContext): void {
	if (context.preprocessing) {
		const columns: readonly TabularOutputColumn[] = context.preprocessing.outputColumns;
		void columns;
	}
}

void typeCheckOutputColumns;

describe('invokeFittedModelHook', () => {
	it('accepts functions and an absent hook, and rejects other values', () => {
		expect(() => assertFittedModelHook(undefined)).not.toThrow();
		expect(() => assertFittedModelHook(() => undefined)).not.toThrow();
		for (const value of [1, 'x', {}, null])
			expect(() => assertFittedModelHook(value)).toThrow(
				expect.objectContaining({ code: 'invalid-request' })
			);
	});

	it('disposes each tensor once after a synchronous return', async () => {
		const c = context();
		const seen: unknown[] = [];
		await invokeFittedModelHook(
			(model, ctx) => {
				seen.push(model, ctx);
				expect(c.training.disposals()).toBe(0);
			},
			'model',
			c.value,
			undefined
		);
		expect(seen).toEqual(['model', c.value]);
		expect(c.training.disposals()).toBe(1);
		expect(c.validation.disposals()).toBe(1);
	});

	it('awaits an asynchronous hook before disposing', async () => {
		const c = context();
		let release!: () => void;
		const gate = new Promise<void>((resolve) => {
			release = resolve;
		});
		let finished = false;
		const call = invokeFittedModelHook(() => gate, 'm', c.value, undefined).then(() => {
			finished = true;
		});
		await Promise.resolve();
		expect(finished).toBe(false);
		expect(c.training.disposals()).toBe(0);
		release();
		await call;
		expect(c.training.disposals()).toBe(1);
		expect(c.validation.disposals()).toBe(1);
	});

	it('wraps synchronous throws and rejections as callback-failed with the cause', async () => {
		for (const hook of [
			() => {
				throw new Error('sync boom');
			},
			() => Promise.reject(new Error('async boom'))
		]) {
			const c = context();
			const [outcome] = await Promise.allSettled([
				invokeFittedModelHook(hook, 'm', c.value, undefined)
			]);
			if (outcome.status !== 'rejected') throw new Error('Expected a rejection.');
			expect(outcome.reason).toBeInstanceOf(TrainingError);
			expect(outcome.reason.code).toBe('callback-failed');
			expect(outcome.reason.message.startsWith('onModel hook failed:')).toBe(true);
			expect(outcome.reason.cause).toBeInstanceOf(Error);
			expect(c.training.disposals()).toBe(1);
			expect(c.validation.disposals()).toBe(1);
		}
		const thrown = { not: 'an error' };
		const [raw] = await Promise.allSettled([
			invokeFittedModelHook(
				() => {
					throw thrown;
				},
				'm',
				context().value,
				undefined
			)
		]);
		if (raw.status !== 'rejected') throw new Error('Expected a rejection.');
		expect(raw.reason.cause).toBe(thrown);
	});

	it('stops waiting on abort, disposes tensors once and ignores a late rejection', async () => {
		const c = context();
		const controller = new AbortController();
		let reject!: (error: Error) => void;
		const pending = new Promise<void>((_, fail) => {
			reject = fail;
		});
		const unhandled: unknown[] = [];
		const listener = (reason: unknown) => unhandled.push(reason);
		process.on('unhandledRejection', listener);
		try {
			const call = invokeFittedModelHook(() => pending, 'm', c.value, controller.signal);
			await Promise.resolve();
			controller.abort();
			await expect(call).rejects.toMatchObject({ name: 'AbortError' });
			expect(c.training.disposals()).toBe(1);
			expect(c.validation.disposals()).toBe(1);
			reject(new Error('late'));
			await new Promise((resolve) => setTimeout(resolve, 10));
			expect(unhandled).toEqual([]);
			expect(c.training.disposals()).toBe(1);
		} finally {
			process.off('unhandledRejection', listener);
		}
	});

	it('never calls the hook for a pre-aborted signal and still releases the tensors', async () => {
		const c = context();
		const controller = new AbortController();
		controller.abort();
		let calls = 0;
		await expect(
			invokeFittedModelHook(
				() => {
					calls += 1;
				},
				'm',
				c.value,
				controller.signal
			)
		).rejects.toMatchObject({ name: 'AbortError' });
		expect(calls).toBe(0);
		expect(c.training.disposals()).toBe(1);
	});
});

describe('buildHookPreprocessing', () => {
	it('builds owned float64 tensors from the frozen transformer and copies the validation buffer', () => {
		const columns = [
			{ name: 'n', kind: 'numeric' as const },
			{ name: 'c', kind: 'categorical' as const, categories: ['a', 'b'] }
		];
		const codes = new Float64Array([1, 0, 2, 1, 3, 0]);
		const fitted = fitTabularPreprocessor(codes, 3, { columns });
		const width = fitted.featureNamesOut.length;
		const validation = new Float64Array(width * 2).fill(7);
		const built = buildHookPreprocessing(fitted, columns, codes, 3, validation, 'unit');
		expect(built.featureNamesOut).toEqual(fitted.featureNamesOut);
		expect(built.outputColumns).toEqual(fitted.outputColumns);
		expect(built.trainingFeatures.shape).toEqual([3, width]);
		expect(built.trainingFeatures.dtype).toBe('float64');
		expect(built.validationFeatures!.shape).toEqual([2, width]);
		validation.fill(0);
		expect(Array.from(built.validationFeatures!.data, Number)).toEqual(
			new Array(2 * width).fill(7)
		);
		const refit = buildHookPreprocessing(fitted, columns, codes, 3, undefined, 'unit');
		expect(refit.validationFeatures).toBeUndefined();
		built.trainingFeatures.dispose();
		built.validationFeatures!.dispose();
		refit.trainingFeatures.dispose();
	});
});
